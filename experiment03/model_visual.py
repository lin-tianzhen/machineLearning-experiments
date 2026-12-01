import os
import sys
import torch
import netron

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from experiment03 import SimpleCNN

ONNX_PATH = os.path.join(BASE_DIR, "cnn.onnx")
 
model = SimpleCNN()
model.eval()  # 关闭 Dropout，否则导出会警告且图不确定
 
input = torch.ones((1,1,28,28))
 
with torch.no_grad():
    torch.onnx.export(model, input, f=ONNX_PATH)   # 导出 .onnx 文件到脚本目录

address = netron.start(ONNX_PATH, address=("localhost", 8080), browse=True)  # 展示结构图
print(f"服务已启动: http://{address[0]}:{address[1]}")
print("按 Ctrl+C 结束服务")
netron.wait()   # 关键：保持主线程存活，否则守护线程随进程退出而终止