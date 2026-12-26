# import numpy as np
# AH=np.array([[1,1,0,0],[1,0,1,0],[1,0,0,1],[0,1,0,1],[0,0,1,1],[1,1,1,0],[1,1,0,1],[1,0,1,1],[0,1,1,1],[1,1,1,1]])
# A=AH.T

# g=np.dot(AH,A)

# gg=np.linalg.pinv(g)
# print(gg)
# # print(np.eye(len(AH[0]))-gg)
# print("********")
# p=(A @ gg @ AH)
# print(np.eye(len(p))-p)
from sympy import symbols, Eq,simplify,expand,factor_terms
import sympy
from sympy import *
from scipy.sparse import csr_matrix
x,y=symbols("x,y")

a=- 10
a += 5*x +6*y
# print(a)
c=(a)*(a)


# print((c.args))
# # sympy.core.power.Pow
# exit()

# c=simplify(c, ratio=0)
# c=expand(c)
# c=simplify(c, ratio=0)
# coeff, args = c.as_coeff_add()
# print(coeff)

# for gg in args:
#     print(gg.args)

#     print(type(gg.args[1]))
#     if not isinstance((gg.args[1]),sympy.core.symbol.Symbol):
#         # print("ok:",type(gg.args[1]))
#         print("pow:",type(gg.args[1].args))
#         print(gg.args[1].args)
#     # print(args[0])
#     # print((args[0].args[1]))
# import mip
# import numpy as np

# c=[1,2,4,8,16,32,64,128]
# row_ind=[0,0,0,3,5,6,6,1]
# col_ind=[0,1,0,6,5,5,6,1]
# gg=csr_matrix((c, (row_ind, col_ind)), shape=(8, 8))

# print(gg.toarray())
# print(np.sum(gg[2:7, 2:7]))


            # import community as community_louvain
            # import networkx as nx
            # import matplotlib.pyplot as plt
            # import matplotlib.cm as cm
            
            # # 加载karate俱乐部图
            # G = nx.karate_club_graph()

            # # 计算最优分区
            # partition = community_louvain.best_partition(G,resolution=5)

            # print(partition)

            # # 绘制结果（可选）
            # pos = nx.spring_layout(G)
            # plt.figure(figsize=(6,6))
            # nx.draw_networkx_nodes(G, pos, cmap=plt.cm.coolwarm)
            # nx.draw_networkx_edges(G, pos, alpha=0.5)
            # plt.title('Louvain communities')
            # # plt.show()
            # cmap = cm.get_cmap('viridis', max(partition.values()) + 1)
            # nx.draw_networkx_nodes(G, pos, partition.keys(), node_size=40,
            #                     cmap=cmap, node_color=list(partition.values()))
            # nx.draw_networkx_edges(G, pos, alpha=0.5)
            # plt.show()


# import numpy as np

# # 创建一个无向图的邻接矩阵
# adj_matrix = np.array([
#     [0, 1, 0, 1],
#     [1, 0, 1, 0],
#     [0, 1, 0, 1],
#     [1, 0, 1, 0]
# ])

# # 将邻接矩阵转换为networkx的Graph对象

# G = nx.from_numpy_array(adj_matrix)

# # 打印图的边信息
# print("图的边:", G.edges())

a=10
print(a)
print(str(bin(a)))
sum_=0
for i in range(len(str(bin(a)))-3):
    sum_+=2**i
    print(2**i)
print(a-sum_)