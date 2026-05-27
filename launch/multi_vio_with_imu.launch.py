from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from pathlib import Path


def generate_launch_description():
    camera_params = LaunchConfiguration("camera_params")
    usb_video_device = LaunchConfiguration("usb_video_device")
    usb_framerate = LaunchConfiguration("usb_framerate")
    usb_pixel_format = LaunchConfiguration("usb_pixel_format")
    imu_launch_package = LaunchConfiguration("imu_launch_package")
    imu_launch_file = LaunchConfiguration("imu_launch_file")

    # Resolve the stable symlink to its real /dev/videoN path.
    # usb_cam requires the real device node, not a relative symlink.
    _usb_symlink = Path("/dev/v4l/by-id/usb-046d_B525_HD_Webcam_5062A740-video-index0")
    if not _usb_symlink.exists():
        raise RuntimeError(
            f"USB camera not found at {_usb_symlink}. "
            "Ensure the Logitech B525 is plugged in, or pass "
            "usb_video_device:=<path> explicitly on the command line."
        )
    default_usb_device = str(_usb_symlink.resolve())

    return LaunchDescription([
        DeclareLaunchArgument(
            "camera_params",
            default_value=PathJoinSubstitution(
                [FindPackageShare("arducam_camarray_wrapper"), "config", "arducam_quadcam.yaml"]
            ),
            description="Path to Arducam quadcam parameter file",
        ),
        DeclareLaunchArgument(
            "usb_video_device",
            default_value=default_usb_device,
            description="USB camera V4L2 device path (stable /dev/v4l/by-id symlink)",
        ),
        DeclareLaunchArgument(
            "usb_framerate",
            default_value="10.0",
            description="USB camera frame rate in Hz (1920x1080 supports max 5 Hz)",
        ),
        DeclareLaunchArgument(
            "usb_pixel_format",
            default_value="mjpeg2rgb",
            description=(
                "yuyv2rgb: plain image_raw (no compression). "
                "mjpeg2rgb: camera encodes MJPEG over USB then driver decodes to image_raw "
                "(same output, lower USB bandwidth). "
                "Both publish on /usb_cam/image_raw."
            ),
        ),
        DeclareLaunchArgument(
            "imu_launch_package",
            default_value="xsens_mti_ros2_driver",
            description="Package containing the IMU launch file",
        ),
        DeclareLaunchArgument(
            "imu_launch_file",
            default_value="xsens_mti_node.launch.py",
            description="IMU launch filename",
        ),
        Node(
            package="arducam_camarray_wrapper",
            executable="arducam_quadcam_node",
            name="arducam_quadcam_node",
            output="screen",
            parameters=[camera_params],
        ),
        Node(
            package="usb_cam",
            executable="usb_cam_node_exe",
            name="usb_cam",
            output="screen",
            parameters=[
                {
                    "video_device": usb_video_device,
                    "framerate": usb_framerate,
                    "image_width": 1920,
                    "image_height": 1080,
                    "pixel_format": usb_pixel_format,
                }
            ],
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution(
                    [FindPackageShare(imu_launch_package), "launch", imu_launch_file]
                )
            )
        ),
    ])
