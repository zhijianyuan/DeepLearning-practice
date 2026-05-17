# 斋藤《深度学习入门》第 3 章 - 激活函数
# 5/8 - step / sigmoid / ReLU + matplotlib 画曲线
# 规则：合上书重敲，不抄
import numpy as np
import matplotlib.pyplot as plt
import math
# def step_function(x):
#     if x>0:
#         return 1
#     else:
#         return 0

# def sigmoid_function(x):
#     return 1/(1+math.exp(-x))

# def ReLU(x):
#     if x>0:
#         return x
#     else:
#         return 0

#书上的内容
def step_function(x):
    return np.array(x>0,dtype=int)

def sigmoid_function(x):
    return 1/(1+np.exp(-x))

def ReLU(x):
    return np.maximum(0,x)
# 画图


# x = np.arange(-5.0, 5.0, 0.1)
# y_step = np.array([step_function(i) for i in x])
# y_sigmoid = np.array([sigmoid_function(i) for i in x])
# y_relu = np.array([ReLU(i) for i in x])

# plt.plot(x, y_step, label='Step')
# plt.plot(x, y_sigmoid, label='Sigmoid')
# plt.plot(x, y_relu, label='ReLU')
# plt.xlabel('x')
# plt.ylabel('y')
# plt.title('Activation Functions')
# plt.legend()
# plt.show()

x = np.arange(-5.0, 5.0, 0.1)
y_step = step_function(x)
y_sigmoid = sigmoid_function(x) 
y_relu = ReLU(x)

plt.plot(x,y_step,label='step')
plt.plot(x,y_sigmoid,label ='sigmoid')
plt.plot(x,y_relu,label = 'relu')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Activation Functions')
plt.legend()
plt.show()