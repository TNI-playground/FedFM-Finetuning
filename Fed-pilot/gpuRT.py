import subprocess
import time
from datetime import datetime

def get_process_memory_usage(pid):
    try:
        # 执行 nvidia-smi 命令并捕获输出
        result = subprocess.run(
            ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,nounits,noheader'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        # 解析输出
        output = result.stdout.strip().split('\n')
        for line in output:
            parts = line.split(',')
            current_pid = int(parts[0].strip())
            if current_pid == pid:
                used_memory = float(parts[1].strip())
                return used_memory
        return None
    except Exception as e:
        print(f"Error: {e}")
        return None

# 目标进程的 PID
target_pid = 854108

# 实时监控
try:
    start_time = time.time()
    memory_usage_peak = 0

    while True:
        used_memory = get_process_memory_usage(target_pid)
        current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]  # 获取当前时间并格式化
        if used_memory is not None:
            print(f"{current_time} - PID {target_pid}: Used Memory: {used_memory:.1f} MiB")
            if used_memory > memory_usage_peak:
                memory_usage_peak = used_memory
        else:
            print(f"{current_time} - PID {target_pid} not found.")
        
        # 每 60 秒统计一次峰值
        if time.time() - start_time >= 5:
            print(f"Peak Memory Usage in the last 60 seconds: {memory_usage_peak:.1f} MiB")
            memory_usage_peak = 0
            start_time = time.time()
        
        # time.sleep(0.01)  # 等待 0.1 秒
except KeyboardInterrupt:
    print("Monitoring stopped.")