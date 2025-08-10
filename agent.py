import NeuralNetwork as nn
import numpy as np
import ast
import os

class agent():
    def __init__(self, layer_sizes, input, agent_num):
        net = nn.NeuralNetwork(layer_sizes)
        try:
            os.mkdir("agents")
        except FileExistsError:
            pass
        if os.path.exists(f"agents/agent{agent_num}.npz"):
            loaded_agent_weights = np.load(f"agents/agent{agent_num}.npz")
            net.weights = [loaded_agent_weights[key] for key in loaded_agent_weights]
        else:
            np.savez(f"agents/agent{agent_num}.npz", *net.weights)
            
        x = net.pradict(input)
        a = x[0] - x[1]
        print(a)

        if a > 0:
            print("Is RED")
        else:
            print("Is BLUE")
agent0 = agent([2,10,10,2], [[0],[0]], 0)