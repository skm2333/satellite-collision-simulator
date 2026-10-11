from pathlib import Path
#从包中倒入碰撞仿真的参数配置、运行一个碰撞工况、把仿真结果保存到文件
from satellite_collision import CollisionConfig, export_run, run_case




if __name__ == "__main__":
    config = CollisionConfig()
    result = run_case(config)
    output = export_run([result], Path(__file__).parent / "results")
    print(f"Captured: {result.captured}")
    print(result.summary().to_string())
    print(f"Results: {output}")
