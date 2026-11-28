from setuptools import find_packages, setup

setup(
    name="os_tools",
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[("share/ament_index/resource_index/packages", ["resource/os_tools"]),
                ("share/os_tools", ["package.xml"]),
                ("share/os_tools/config", ["config/autoware_cluster.yaml"])],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={"console_scripts": [
        "lifecycle_manager = os_tools.lifecycle_manager:main",
        "kitti_to_bag = os_tools.kitti_to_bag:main",
        "eval_lidar = os_tools.eval_lidar:main",
        "benchmark = os_tools.benchmark:main",
        "fault_injector = os_tools.fault_injector:main",
        "make_synthetic_bag = os_tools.make_synthetic_bag:main",
        "sil_report = os_tools.sil_report:main",
    ]},
)
