"""Prepare EasyColor for the official SVRaster commands; no training is launched."""
import argparse
from pathlib import Path
from src.dataloader.reader_easycolor import prepare_easycolor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='Raw capture with all_image/all_pcd_body/lidar_poses.txt')
    parser.add_argument('--calibration', default=str(Path(__file__).parent/'cfg/easycolor_r3lio_calibration.yaml'))
    parser.add_argument('--output', required=True, help='New prepared-data directory outside the raw capture')
    parser.add_argument('--camera-poses', help='EasyColor camera_poses.txt export (TUM T_world_body, one pose per image)')
    parser.add_argument('--map-file', help='Optional world-frame XYZ map; not a body-frame scan')
    parser.add_argument('--scan-stride', type=int, default=5)
    parser.add_argument('--voxel-size', type=float, default=.06)
    parser.add_argument('--max-points', type=int, default=250000)
    parser.add_argument('--min-range', type=float, default=.5)
    parser.add_argument('--max-range', type=float, default=20.)
    parser.add_argument('--tolerance', type=float, default=.15)
    parser.add_argument('--endpoint-tolerance', type=float, default=1.1)
    args = parser.parse_args()
    metadata = prepare_easycolor(
        args.source, args.calibration, args.output, scan_stride=args.scan_stride,
        voxel_size=args.voxel_size, max_points=args.max_points, min_range=args.min_range,
        max_range=args.max_range, tolerance=args.tolerance, endpoint_tolerance=args.endpoint_tolerance,
        map_file=args.map_file, camera_poses_file=args.camera_poses,
    )
    print(f'Prepared {len(metadata["frames"])} native-size images, {metadata["map_points"]} LiDAR points: {args.output}')


if __name__ == '__main__':
    main()
