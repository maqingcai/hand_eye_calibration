# coding=utf-8
# pyright: reportMissingImports=false, reportUndefinedVariable=false, reportWildcardImportFromLibrary=false
# 海康 MVS SDK 通过 sys.path 动态加载，静态分析器无法解析以下符号，故关闭相关检查。
import json
import logging,os
import socket
import time
import sys
import platform
from ctypes import POINTER, byref, cast, memset, sizeof, c_ubyte

import numpy as np
import cv2

from libs.log_setting import CommonLog
from libs.auxiliary import create_folder_with_date, get_ip, popup_message

# 加载海康MVS Python SDK
# Windows 下安装 MVS 客户端后会自动设置环境变量 MVCAM_COMMON_RUNENV
# 指向 MVS\Development 目录，其下的 Samples\Python\MvImport 即 Python SDK
if platform.system() == 'Windows':
    _mvs_runenv = os.getenv('MVCAM_COMMON_RUNENV')
    if not _mvs_runenv:
        raise EnvironmentError(
            "未检测到环境变量 MVCAM_COMMON_RUNENV，请确认已正确安装海康 MVS 客户端"
        )
    sys.path.append(os.path.join(_mvs_runenv, "Samples", "Python", "MvImport"))
else:
    # Linux 下，请将 MVS 安装目录中的 MvImport 拷贝到本项目根目录，或加入 PYTHONPATH
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "MvImport"))

from MvCameraControl_class import *  # noqa: E402, F401, F403

cam0_origin_path = create_folder_with_date() # 提前建立好的存储照片文件的目录


logger_ = logging.getLogger(__name__)
logger_ = CommonLog(logger_)

def callback(frame):

    scaling_factor = 1.0
    scaling_factor_show = 0.5
    global count

    cv_img = cv2.resize(frame, None, fx=scaling_factor, fy=scaling_factor, interpolation=cv2.INTER_AREA)
    cv_show = cv2.resize(frame, None, fx=scaling_factor_show, fy=scaling_factor_show, interpolation=cv2.INTER_AREA)
    cv2.imshow("Capture_Video", cv_show)  # 窗口显示，显示名为 Capture_Video

    k = cv2.waitKey(30) & 0xFF  # 每帧数据延时 1ms，延时不能为 0，否则读取的结果会是静态帧

    if k == ord('s'):  # 若检测到按键 ‘s’，打印字符串

        socket_command = '{"command": "get_current_arm_state"}'
        state,pose = send_cmd(client,socket_command)
        logger_.info(f'获取状态：{"成功" if state else "失败"}，{f"当前位姿为{pose}" if state else None}')
        if state:

            filename = os.path.join(cam0_origin_path,"poses.txt")

            with open(filename, 'a+') as f:
                # 将列表中的元素用空格连接成一行
                pose_ = [str(i) for i in pose]
                new_line = f'{",".join(pose_)}\n'
                # 将新行附加到文件的末尾
                f.write(new_line)

            image_path = os.path.join(cam0_origin_path,f"{str(count)}.jpg")
            cv2.imwrite(image_path , cv_img)
            logger_.info(f"===采集第{count}次数据！")

        count += 1

    else:
        pass


def send_cmd(client, cmd, get_pose=True):
    """
    发送命令到机械臂并可选择性地获取姿态(pose)数据

    参数:
    client: socket客户端连接
    cmd: 要发送的命令字符串或JSON字符串
    get_pose: 是否需要获取pose数据

    返回:
    如果get_pose为True，返回tuple (状态, pose或错误信息)
    如果get_pose为False，返回布尔值表示命令是否成功发送
    """
    client.send(cmd.encode('utf-8'))

    if not get_pose:
        response = client.recv(1024).decode('utf-8')
        logger_.info(f"response:{response}")
        return True

    time.sleep(0.1)
    response = client.recv(4096).decode('utf-8')  # 增大接收缓冲区
    logger_.info(f'response:{response}')

    try:
        decoder = json.JSONDecoder()
        data_list = []
        index = 0
        # 分割并解析所有可能的JSON对象
        while index < len(response):
            try:
                # 跳过空白字符
                while index < len(response) and response[index].isspace():
                    index += 1
                if index >= len(response):
                    break
                obj, idx = decoder.raw_decode(response[index:])
                data_list.append(obj)
                index += idx
            except json.JSONDecodeError as e:
                logger_.error(f"JSON解析错误：{str(e)}")
                break

        # 寻找最后一个包含目标状态的响应
        target_data = None
        for data in reversed(data_list):
            if data.get("state") == "current_arm_state":
                target_data = data
                break

        if not target_data:
            return False, "未找到有效的机械臂状态响应"

        # 检查错误码
        if target_data["arm_state"]["err"] != [0]:
            return False, f"机械臂报错: {target_data['arm_state']['err']}"

        # 转换单位
        pose_raw = target_data["arm_state"]["pose"]
        pose_converted = [
            pose_raw[0] / 1000000,  # x: 0.001mm → m
            pose_raw[1] / 1000000,  # y: 0.001mm → m
            pose_raw[2] / 1000000,  # z: 0.001mm → m
            pose_raw[3] / 1000,    # rx: 0.001rad → rad
            pose_raw[4] / 1000,    # ry: 0.001rad → rad
            pose_raw[5] / 1000     # rz: 0.001rad → rad
        ]

        return True, pose_converted

    except json.JSONDecodeError:
        return False, "JSON解析错误"
    except KeyError as e:
        return False, f"响应缺少关键字段: {str(e)}"
    except Exception as e:
        return False, f"处理响应时发生错误: {str(e)}"
def displayHikCam():
    """通过海康 MVS SDK 取流，并把图像送给 callback 显示/保存。"""

    global count
    count = 1

    # 1. 初始化 SDK
    MvCamera.MV_CC_Initialize()

    cam = None
    grabbing_started = False
    try:
        # 2. 枚举设备（GigE / USB3 / CameraLink / CoaXPress / XoF）
        device_list = MV_CC_DEVICE_INFO_LIST()
        tlayer_type = (MV_GIGE_DEVICE | MV_USB_DEVICE | MV_GENTL_CAMERALINK_DEVICE
                       | MV_GENTL_CXP_DEVICE | MV_GENTL_XOF_DEVICE)
        ret = MvCamera.MV_CC_EnumDevices(tlayer_type, device_list)
        if ret != 0:
            raise RuntimeError(f"枚举海康相机失败，错误码: 0x{ret:x}")
        if device_list.nDeviceNum == 0:
            raise RuntimeError("未发现海康相机，请检查相机连接与驱动")

        logger_.info(f"共发现 {device_list.nDeviceNum} 台海康相机，默认连接第 0 台")

        # 3. 创建句柄、打开设备
        st_device = cast(device_list.pDeviceInfo[0],
                         POINTER(MV_CC_DEVICE_INFO)).contents
        cam = MvCamera()
        ret = cam.MV_CC_CreateHandle(st_device)
        if ret != 0:
            raise RuntimeError(f"创建相机句柄失败，错误码: 0x{ret:x}")

        ret = cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
        if ret != 0:
            raise RuntimeError(f"打开相机设备失败，错误码: 0x{ret:x}")

        # 4. GigE 相机：探测最佳网络包大小
        if st_device.nTLayerType in (MV_GIGE_DEVICE, MV_GENTL_GIGE_DEVICE):
            packet_size = cam.MV_CC_GetOptimalPacketSize()
            if int(packet_size) > 0:
                ret = cam.MV_CC_SetIntValue("GevSCPSPacketSize", packet_size)
                if ret != 0:
                    logger_.warning(f"设置最佳包大小失败，错误码: 0x{ret:x}")
            else:
                logger_.warning(f"获取最佳包大小失败，错误码: 0x{packet_size:x}")

        # 5. 关闭触发模式，使用连续采集
        ret = cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
        if ret != 0:
            raise RuntimeError(f"关闭触发模式失败，错误码: 0x{ret:x}")

        # 6. 开始取流
        ret = cam.MV_CC_StartGrabbing()
        if ret != 0:
            raise RuntimeError(f"开始取流失败，错误码: 0x{ret:x}")
        grabbing_started = True

        logger_.info(f"开始手眼标定程序，当前程序版号V1.0.0")

        st_out_frame = MV_FRAME_OUT()
        memset(byref(st_out_frame), 0, sizeof(st_out_frame))

        # 用来承接转换后 BGR 数据的目的缓冲区，按需扩容
        dst_buf = None
        dst_buf_size = 0

        while True:
            ret = cam.MV_CC_GetImageBuffer(st_out_frame, 1000)
            if ret != 0 or st_out_frame.pBufAddr is None:
                logger_.warning(f"取流超时或失败，错误码: 0x{ret:x}")
                continue

            try:
                width = st_out_frame.stFrameInfo.nWidth
                height = st_out_frame.stFrameInfo.nHeight
                src_pixel_type = st_out_frame.stFrameInfo.enPixelType

                # 把任意原始像素格式（Mono8/Bayer/YUV/...）统一转成 BGR8，方便 OpenCV 处理
                bgr_size = width * height * 3
                if dst_buf is None or dst_buf_size < bgr_size:
                    dst_buf = (c_ubyte * bgr_size)()
                    dst_buf_size = bgr_size

                convert_param = MV_CC_PIXEL_CONVERT_PARAM_EX()
                memset(byref(convert_param), 0, sizeof(convert_param))
                convert_param.nWidth = width
                convert_param.nHeight = height
                convert_param.pSrcData = st_out_frame.pBufAddr
                convert_param.nSrcDataLen = st_out_frame.stFrameInfo.nFrameLen
                convert_param.enSrcPixelType = src_pixel_type
                convert_param.enDstPixelType = PixelType_Gvsp_BGR8_Packed
                convert_param.pDstBuffer = dst_buf
                convert_param.nDstBufferSize = bgr_size

                ret_conv = cam.MV_CC_ConvertPixelTypeEx(convert_param)
                if ret_conv != 0:
                    logger_.warning(f"像素格式转换失败，错误码: 0x{ret_conv:x}")
                    continue

                # 把 ctypes buffer 转 numpy 数组并 copy 一份给上层使用
                color_image = np.frombuffer(dst_buf, dtype=np.uint8,
                                            count=bgr_size).reshape((height, width, 3)).copy()
                callback(color_image)
            finally:
                cam.MV_CC_FreeImageBuffer(st_out_frame)

    except Exception as e:
        logger_.error_(f"相机连接异常：{e}")
        popup_message("提醒", f"相机异常：{e}")
        sys.exit(1)

    finally:
        if cam is not None:
            if grabbing_started:
                cam.MV_CC_StopGrabbing()
            cam.MV_CC_CloseDevice()
            cam.MV_CC_DestroyHandle()
        MvCamera.MV_CC_Finalize()
        cv2.destroyAllWindows()


if __name__ == '__main__':

    robot_ip = get_ip()



    logger_.info(f'robot_ip:{robot_ip}')

    if robot_ip:

        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client.connect((robot_ip, 8080))
        socket_command = '{"command":"set_change_work_frame","frame_name":"Base"}'
        send_cmd(client,socket_command,get_pose = False)

    else:

        popup_message("提醒", "机械臂ip没有ping通")
        sys.exit(1)

    displayHikCam()
