"""Check the default dashboard bindings, optionally against a running viewer."""

import argparse
import ast
import io
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ROOT / "docker/splatslam"


def check_layout():
    layout = ET.parse(ROOT / "config/plotjuggler/splatslam.pj4.xml")
    stream = layout.find(".//streamInfo")
    config = json.loads(stream.find("plugin").text)
    topics = {t["name"]: t["type"] for t in config["selected_topics"]}
    assert len(topics) == len(config["selected_topics"])
    # Read the metric contract without importing NumPy, ROS or CUDA on the host.
    module = ast.parse((MODULES / "ros_output.py").read_text())
    view_frame = next(
        ast.literal_eval(statement.value)
        for statement in module.body
        if isinstance(statement, ast.Assign) and statement.targets[0].id == "VIEW_FRAME"
    )
    scene = layout.find(".//scene3d")
    assert scene.get("fixed_frame") == view_frame and scene.get("fixed_frame_mode") == "explicit"
    assert scene.get("camera_model") == "orbit" and not scene.get("follow_frame")
    assert scene.find(".//pointcloud").get("shape") == "point"
    metrics = next(
        ast.literal_eval(statement.value)
        for statement in module.body
        if isinstance(statement, ast.Assign) and statement.targets[0].id == "METRICS"
    )
    expected = {
        "/splatslam/path": "nav_msgs/msg/Path",
        "/splatslam/points": "sensor_msgs/msg/PointCloud2",
        "/splatslam/rgb": "sensor_msgs/msg/Image",
        "/splatslam/depth": "sensor_msgs/msg/Image",
        "/splatslam/trajectory_xy": "geometry_msgs/msg/Point",
        "/splatslam/trajectory_xy/ground_truth": "geometry_msgs/msg/Point",
        **{f"/splatslam/metrics/{key}": "std_msgs/msg/Float64" for key in metrics},
    }
    # TF is a dependency of the cloud and path, not a separate visible layer.
    assert topics == {**expected, "/tf_static": "tf2_msgs/msg/TFMessage"}
    shown = set()
    for item in layout.findall(".//layer") + layout.findall(".//curve"):
        for key in ("topic_name", "topic", "x_topic", "y_topic"):
            if key in item.attrib:
                shown.add(item.attrib[key])
                prefix = key[:2] if key in ("x_topic", "y_topic") else ""
                assert item.attrib[prefix + "dataset_path"] == "pj-stream://" + stream.get("id")
    assert shown == set(expected)
    plot = layout.find(".//plot[@id='splatslam-trajectory-xy']")
    assert plot.get("mode") == "XYPlot"
    curves = {c.get("name"): c for c in plot.findall("curve")}
    for name, suffix in (("Estimated", ""), ("Ground truth", "/ground_truth")):
        for axis in "xy":
            assert curves[name].get(axis + "_topic") == "/splatslam/trajectory_xy" + suffix
            assert curves[name].get(axis + "_field") == axis
    print(f"Verified all {len(topics)} dashboard bindings")


def check_subscribers():
    import numpy as np

    sys.path.insert(0, str(MODULES))
    from ros_camera import Camera
    from ros_output import Outputs, ReferencePath, cloud_bytes

    with Camera() as camera:
        start = time.time()
        reference = ReferencePath(
            io.StringIO("".join(f"{start + i * 0.05} 0 {i * 0.1} 0 0 0 0 1\n" for i in range(10)))
        )
        output = Outputs(camera.node, reference)
        pubs = [
            camera.rgb,
            camera.depth,
            output.points,
            output.path,
            output.xy,
            output.truth,
            *output.metrics,
        ]
        deadline = time.monotonic() + 20
        while True:
            missing = [pub.topic_name for pub in pubs if not pub.get_subscription_count()]
            if not camera.node.count_subscribers("/tf_static"):
                missing.append("/tf_static")
            if not missing:
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"Missing PlotJuggler subscriptions {missing}")
            time.sleep(0.1)
        rgb = np.full((480, 640, 3), 128, np.uint8)
        depth = np.ones((480, 640), np.float32)
        xyz = np.array([[-0.2, 0.0, 1.0], [0.2, 0.0, 1.0]])
        cloud = cloud_bytes(xyz, np.zeros_like(xyz))
        for i in range(10):
            stamp = start + i * 0.05
            pose = np.eye(4)[:3]
            pose[0, 3] = i * 0.05
            camera.publish(stamp, rgb, depth, (500, 500, 320, 240))
            output.publish(stamp, pose, [float(i)] * len(output.metrics), cloud)
            time.sleep(0.15)
        assert all(pub.get_subscription_count() for pub in pubs)
        print(f"Confirmed /tf_static and published test messages to {len(pubs)} live topics")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ros", action="store_true", help="Use an isolated ROS graph with a viewer"
    )
    args = parser.parse_args()
    check_layout()
    if args.ros:
        check_subscribers()
