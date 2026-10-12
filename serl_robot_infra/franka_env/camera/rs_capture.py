import numpy as np
import pyrealsense2 as rs  # Intel RealSense cross-platform open-source API


class RSCapture:
    def get_device_serial_numbers(self):
        devices = rs.context().devices
        return [d.get_info(rs.camera_info.serial_number) for d in devices]

    def __init__(
        self,
        name,
        serial_number,
        dim=(640, 480),
        fps=15,
        depth=False,
        exposure=40000,
        fallback_dims=(),
    ):
        self.name = name
        available_serials = self.get_device_serial_numbers()
        if serial_number not in available_serials:
            raise RuntimeError(
                f"RealSense camera {name!r} expects serial_number {serial_number!r}, "
                f"but detected devices are {available_serials}."
            )
        self.serial_number = serial_number
        self.depth = depth
        requested_dims = list(dict.fromkeys((dim, *fallback_dims)))
        start_errors = []
        for stream_dim in requested_dims:
            pipe = rs.pipeline()
            cfg = rs.config()
            cfg.enable_device(self.serial_number)
            cfg.enable_stream(
                rs.stream.color,
                stream_dim[0],
                stream_dim[1],
                rs.format.bgr8,
                fps,
            )
            if self.depth:
                cfg.enable_stream(
                    rs.stream.depth,
                    stream_dim[0],
                    stream_dim[1],
                    rs.format.z16,
                    fps,
                )
            try:
                profile = pipe.start(cfg)
            except RuntimeError as exc:
                start_errors.append(f"{stream_dim[0]}x{stream_dim[1]}: {exc}")
                continue

            self.pipe = pipe
            self.cfg = cfg
            self.profile = profile
            self.dim = stream_dim
            if stream_dim != dim:
                print(
                    f"RealSense camera {self.name!r} could not start at "
                    f"{dim[0]}x{dim[1]}; using fallback "
                    f"{stream_dim[0]}x{stream_dim[1]} at {fps} FPS."
                )
            break
        else:
            modes = ", ".join(f"{w}x{h}" for w, h in requested_dims)
            raise RuntimeError(
                f"Could not start RealSense camera {self.name!r} using "
                f"{modes} at {fps} FPS ({'; '.join(start_errors)})."
            )
        self.s = None
        for sensor in self.profile.get_device().query_sensors():
            if sensor.supports(rs.option.exposure):
                self.s = sensor
                self.s.set_option(rs.option.exposure, exposure)
                break
        if self.s is None:
            print(
                f"Warning: RealSense camera {self.name!r} has no sensor that "
                "supports manual exposure; leaving exposure unchanged."
            )

        # Create an align object
        # rs.align allows us to perform alignment of depth frames to others frames
        # The "align_to" is the stream type to which we plan to align depth frames.
        align_to = rs.stream.color
        self.align = rs.align(align_to)

    def read(self):
        frames = self.pipe.wait_for_frames()
        aligned_frames = self.align.process(frames)
        color_frame = aligned_frames.get_color_frame()
        if self.depth:
            depth_frame = aligned_frames.get_depth_frame()

        if color_frame.is_video_frame():
            image = np.asarray(color_frame.get_data())
            if self.depth and depth_frame.is_depth_frame():
                depth = np.expand_dims(np.asarray(depth_frame.get_data()), axis=2)
                return True, np.concatenate((image, depth), axis=-1)
            else:
                return True, image
        else:
            return False, None

    def close(self):
        self.pipe.stop()
        self.cfg.disable_all_streams()
