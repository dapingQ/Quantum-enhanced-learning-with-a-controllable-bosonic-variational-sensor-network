import numpy as np

from main import *

datatype = "displacement_one_dimensional_linear"
entangle = "UEMR"
n_constraint = 1.0
Nt = 5
depth = 15
N = 10000
Nr = 10
disp = True
save = True
epsilonlist = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
deltalist = [0.0]
randomizationlist = np.arange(Nr)
disp_frequency = 100
save_frequency = 10


def target(x, data):
    result = total_error_displacement_onemode_mulstate(data=data, parameters=x, depth=depth, Nt=Nt,
                                                       entangle=entangle)
    n = result[1]
    return result[0] + (n - n_constraint) ** 2, n, result[2]


def minimize_target(epsilon_delta_randomization, N=N, disp=disp, save=save):
    epsilon = epsilon_delta_randomization[0]
    delta = epsilon_delta_randomization[1]
    randomization = epsilon_delta_randomization[2]
    data = data_one_dimensional_linear(epsilon, delta, n_data=10)
    n_data = data.shape[0]
    time1 = datetime.now()
    np.random.seed()
    std_dev = np.sqrt(n_constraint / (2 * depth))
    alphas = np.random.randn(4 * depth) * std_dev
    betas = np.random.uniform(-np.pi, np.pi, 4 * depth)
    x = np.concatenate((alphas, betas))
    x = torch.tensor(x, requires_grad=True)
    optimizer = torch.optim.Adam([x], lr=0.1)
    errorlist = []
    inputenergylist = []
    inputstatelist = []
    xlist = []
    scheduler = StepLR(optimizer, step_size=1500, gamma=0.5)
    n_flag = 0
    for nitern in range(N):
        loss, inputenergy, inputstate = target(x, data)
        loss.backward()
        # torch.nn.utils.clip_grad_norm_(x, 0.01)
        optimizer.step()
        optimizer.zero_grad()

        # save the training data
        cost = loss.clone()
        inputenergylist.append(inputenergy.detach().item())
        error = cost.detach().item() - (inputenergylist[nitern] - n_constraint) ** 2
        errorlist.append(error / n_data)
        inputstatelist.append(inputstate.detach().numpy())
        xlist.append(x.detach().numpy())

        if (nitern % save_frequency == 0 or nitern == N - 1) and save:
            filepath = "Data_Save/one_dimensional_linear2/Training/QQ_circuit_" + datatype + "_entangle=%s_Nt=%s_depth=%s_n=%s_N=%s_epsilon=%s_delta=%s_randomization=%s_" % \
                       (entangle, Nt, depth, n_constraint, N, epsilon, delta, randomization)
            indexmin = np.argmin(errorlist)
            np.save(filepath + "error", errorlist)
            np.save(filepath + "energy", inputenergylist)
            np.save(filepath + "inputstate", inputstatelist[indexmin])
            np.save(filepath + "xlist", xlist[indexmin])

        # adjust the learning rate
        scheduler.step()
        if nitern == 200:
            optimizer.param_groups[0]['lr'] = optimizer.param_groups[0]['lr'] * 0.5

        """
        index = nitern - np.argmin(errorlist)
        if index > 100 and nitern - n_flag > 1000:
            n_flag = nitern
            optimizer.param_groups[0]['lr'] = optimizer.param_groups[0]['lr'] * 0.5
            index = 0
        """

        # display the data
        if nitern > 1 and nitern % disp_frequency == 0 and disp:
            print(
                "epsilon:", epsilon,
                "delta:", delta,
                "Nt:", Nt,
                "depth:", depth,
                "n_constraint:", n_constraint,
                "randomization:", randomization,
                "iteration:", nitern,
                "error probability:", errorlist[nitern],
                "input energy:", inputenergylist[nitern],
                "learning rate:", optimizer.param_groups[0]['lr'],
                # "index:", index,
                # "n_flag:", n_flag,
                "running time:", datetime.now() - time1,
                "remaining time:", (datetime.now() - time1) * (N - nitern) / nitern)
    print("epsilon:", epsilon, "delta:", delta, "error", np.min(errorlist))
    return epsilon_delta_randomization, errorlist, inputenergylist, inputstatelist, xlist


def minimize_target_parallel(epsilonlist, deltalist, randomizationlist):
    pool = Pool()  # Create a Pool with the desired number of processes
    variablelist = [(epsilon, delta, randomization)
                    for epsilon in epsilonlist
                    for delta in deltalist
                    for randomization in randomizationlist]
    results = pool.map(minimize_target, variablelist)
    # Save the result
    for i, epsilon in enumerate(epsilonlist):
        for j, delta in enumerate(deltalist):
            results_ij = []
            for k in range(len(results)):
                variable = results[k][0]
                if variable[0] == epsilon and variable[1] == delta:
                    results_ij.append(results[k])
            errorminlist = []
            for l in range(Nr):
                errorminlist.append(np.min(results_ij[l][1]))
            index_random = np.argmin(np.array(errorminlist))
            errorlist_epsilon = results_ij[index_random][1]
            inputenergylist_epsilon = results_ij[index_random][2]
            inputstate_epsilon = results_ij[index_random][3]
            xlist_epsilon = results_ij[index_random][4]
            print(epsilon, delta, np.min(errorlist_epsilon))
            if save:
                filepath = "Data_Save/one_dimensional_linear2/Final/QQ_circuit_" + datatype + "_entangle=%s_Nt=%s_depth=%s_n=%s_N=%s_epsilon=%s_delta=%s_" % \
                           (entangle, Nt, depth, n_constraint, N, epsilon, delta)
                indexmin = np.argmin(errorlist_epsilon)
                np.save(filepath + "error", errorlist_epsilon)
                np.save(filepath + "energy", inputenergylist_epsilon)
                np.save(filepath + "inputstate", inputstate_epsilon[indexmin])
                np.save(filepath + "xlist", xlist_epsilon[indexmin])

    pool.terminate()


time0 = datetime.now()
if __name__ == '__main__':
    minimize_target_parallel(epsilonlist, deltalist, randomizationlist)
    print("total running time:", datetime.now() - time0)
