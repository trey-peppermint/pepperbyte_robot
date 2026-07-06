from glob import glob

from setuptools import find_packages, setup

package_name = "follow_me_perception"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml", "yolov8n.pt"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    tests_require=["pytest"],
    test_suite="tests",
    zip_safe=True,
    maintainer="trey-peppermint",
    maintainer_email="treym@peppermintrobotics.com",
    description="Simulation-first camera-only follow-me perception package.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "camera_target_detector = follow_me_perception.camera_target_detector:main",
            "lidar_track_detector = follow_me_perception.lidar_track_detector:main",
            "follow_controller = follow_me_perception.follow_controller:main",
            "nav_goal_adapter = follow_me_perception.nav_goal_adapter:main",
            "target_fusion = follow_me_perception.target_fusion:main",
        ],
    },
)
