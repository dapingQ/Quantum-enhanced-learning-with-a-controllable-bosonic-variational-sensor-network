import torch

from main import *

# print(error_probability(data_bin, parameters, depth, Nt))
datatype = "one_dimensional_displacemenet_multiple"
entangle = "UEMR"
epsilonlist = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
Dlist = [1]
randomizationlist = np.arange(3)
n_constraint = 1.0
Nt = 5
depth = 15
N = 50
disp = True
save = False
save_frequency = 100
disp_frequency = 10


def target(x, data):
    result = total_error_displacement_onemode_mulstate(data=data, parameters=x, depth=depth, Nt=Nt)
    n = result[1]
    cost = result[0] + (n - n_constraint) ** 2
    return cost, n, result[2]


def minimize_target(epsilon_D_randomization, N=N, disp=disp, save=save):
    epsilon = epsilon_D_randomization[0]
    D = epsilon_D_randomization[1]
    randomization = epsilon_D_randomization[2]
    data = torch.tensor([[epsilon, 0], [D, 0], [(epsilon + D) / 2, 0],
                         [-epsilon, 1], [-D, 1], [-(epsilon + D) / 2, 1]])  # binary

    time1 = datetime.now()
    np.random.seed()
    std_dev = np.sqrt(n_constraint / (2 * depth))
    alphas = np.random.randn(4 * depth) * std_dev
    betas = np.random.uniform(-np.pi, np.pi, 4 * depth)
    x = np.concatenate((alphas, betas))
    x = torch.tensor(x, requires_grad=True)
    optimizer = torch.optim.Adam([x], lr=0.01)
    errorlist = []
    photonnumberlist = []
    inputstatelist = []
    outputormlist = []
    xlist = []
    scheduler = StepLR(optimizer, step_size=1500, gamma=0.5)
    n_flag = 0
    for nitern in range(N):
        loss, photonnumber, inputstate, outputnorm = target(x, data)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # record the training data
        cost = loss.clone()
        photonnumberlist.append(photonnumber.detach().item())
        error = torch.float_power(10, cost).detach().item() - (photonnumberlist[nitern] - n_constraint) ** 2
        errorlist.append(error / 6)
        inputstatelist.append(inputstate.detach().numpy())
        outputormlist.append(outputnorm.detach().numpy())
        xlist.append(x.detach().numpy())

        # save the training data
        filepath = "Data/QQ_circuit_" + datatype + "_Nt=%s_depth=%s_N=%s_epsilon=%s_D=%s_randomization=%s_" \
                   % (Nt, depth, N, epsilon, D, randomization)
        if (nitern % save_frequency == 0 or nitern == N - 1) and save:
            np.save(filepath + "error", errorlist)
            np.save(filepath + "energy", photonnumberlist)
            np.save(filepath + "inputstate", inputstatelist)
            np.save(filepath + "outputnorm", outputormlist)
            np.save(filepath + "xlist", xlist)

        # adjust the learning rate
        scheduler.step()

        """
        index = nitern - np.argmin(errorlist)
        if index > 200 and nitern - n_flag > 1000:
            n_flag = nitern
            optimizer.param_groups[0]['lr'] = optimizer.param_groups[0]['lr'] * 0.5
            index = 0
        """

        # display the data
        if nitern > 1 and nitern % disp_frequency == 0 and disp:
            print(
                "Nt:", Nt,
                "depth:", depth,
                "epsilon:", epsilon,
                "D:", D,
                "randomization:", randomization,
                "iteration:", nitern,
                "error probability:", errorlist[nitern],
                "photon num:", photonnumberlist[nitern],
                "learning rate:", optimizer.param_groups[0]['lr'],
                # "index:", index,
                # "n_flag:", n_flag,
                "running time:", datetime.now() - time1,
                "remaining time:", (datetime.now() - time1) * (N - nitern) / nitern)

    return errorlist, photonnumberlist, inputstatelist, outputormlist, xlist


def minimize_target_parallel(epsilonlist, Dlist, randomizationlist):
    pool = Pool()  # Create a Pool with the desired number of processes
    variablelist = [(epsilon, D, randomization)
                    for epsilon in epsilonlist
                    for D in Dlist
                    for randomization in randomizationlist]
    results = pool.map(minimize_target, variablelist)
    pool.terminate()


time0 = datetime.now()
if __name__ == '__main__':
    minimize_target_parallel(epsilonlist, Dlist, randomizationlist)
    print("total running time:", datetime.now() - time0)
