from setuptools import find_packages, setup

setup(
    name="op_tools",
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[("share/ament_index/resource_index/packages", ["resource/op_tools"]),
                ("share/op_tools", ["package.xml"]),
                ("share/op_tools/config", ["config/autoware_cluster.yaml"])],
    install_requires=["setuptools"],
    tests_require=["pytest"],
    zip_safe=True,
    entry_points={"console_scripts": [
        "lifecycle_manager = op_tools.lifecycle_manager:main",
        "kitti_to_bag = op_tools.kitti_to_bag:main",
        "eval_lidar = op_tools.eval_lidar:main",
        "benchmark = op_tools.benchmark:main",
        "fault_injector = op_tools.fault_injector:main",
        "make_synthetic_bag = op_tools.make_synthetic_bag:main",
        "sil_report = op_tools.sil_report:main",
    ]},
)
