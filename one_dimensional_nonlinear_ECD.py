from main import *

datatype = "displacement_one_dimensional_nonlinear"
entangle = "UEMR"
n_constraint = 1.0
Nt = 10
depth = 15
N = 20000
Nr = 20
disp = True
save = True
epsilonlist = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
delta = 0.00
randomizationlist = np.arange(Nr)
disp_frequency = 2000
save_frequency = 10


def target(x, data):
    result = total_error_displacement_onemode_mulstate(data=data, parameters=x, depth=depth, Nt=Nt, entangle=entangle)
    n = result[1]
    cost = result[0] + (n - n_constraint) ** 2
    return cost, n, result[2]


def minimize_target(epsilon_randomization, N=N, disp=disp, save=save):
    epsilon = epsilon_randomization[0]
    randomization = epsilon_randomization[1]
    data = data_one_dimensional_nonlinear(epsilon, delta, 1)
    n_data = data.shape[0]
    time1 = datetime.now()
    np.random.seed()
    std_dev = np.sqrt(n_constraint / (2 * depth))
    alphas = np.random.randn(4 * depth) * std_dev
    betas = np.random.uniform(-np.pi, np.pi, 4 * depth)
    x = np.concatenate((alphas, betas))
    x = torch.tensor(x, requires_grad=True)
    optimizer = torch.optim.Adam([x], lr=0.01)
    errorlist = []
    inputenergylist = []
    inputstatelist = []
    xlist = []
    scheduler = StepLR(optimizer, step_size=1500, gamma=0.5)
    n_flag = 0
    for nitern in range(N):
        loss, inputenergy, inputstate = target(x, data)
        loss.backward()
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
            filepath = "Data/Training/QQ_circuit_" + datatype + "_entangle=%s_Nt=%s_depth=%s_n=%s_N=%s_epsilon=%s_delta=%s_randomization=%s_" % \
                       (entangle, Nt, depth, n_constraint, N, epsilon, delta, randomization)
            indemxin = np.argmin(errorlist)
            np.save(filepath + "error", errorlist)
            np.save(filepath + "energy", inputenergylist)
            np.save(filepath + "inputstate", inputstatelist[indemxin])
            np.save(filepath + "xlist", xlist[indemxin])

        # adjust the learning rate
        if optimizer.param_groups[0]['lr']>1e-4:
            scheduler.step()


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
                "running time:", datetime.now() - time1,
                "remaining time:", (datetime.now() - time1) * (N - nitern) / nitern)

    return errorlist, inputenergylist, inputstatelist, xlist


def minimize_target_parallel_randomization(epsilonlist, randomizationlist):
    for epsilon in epsilonlist:
        pool = Pool()  # Create a Pool with the desired number of processes
        variablelist = [(epsilon, randomization) for randomization in randomizationlist]
        results = pool.map(minimize_target, variablelist)
        # Save the result
        errorminlist = []
        for k in range(len(results)):
            error = np.min(results[k][0])
            errorminlist.append(error)
        index_random = np.argmin(np.array(errorminlist))
        errorlist = results[index_random][0]
        inputenergylist = results[index_random][1]
        inputstatelist = results[index_random][2]
        xlist = results[index_random][3]
        print(epsilon, delta, np.min(errorlist))
        if save:
            filepath = "Data/Final/QQ_circuit_" + datatype + "_entangle=%s_Nt=%s_depth=%s_n=%s_N=%s_epsilon=%s_delta=%s_" % \
                       (entangle, Nt, depth, n_constraint, N, epsilon, delta)
            indexmin = np.argmin(errorlist)
            np.save(filepath + "error", errorlist)
            np.save(filepath + "energy", inputenergylist)
            np.save(filepath + "inputstate", inputstatelist[indexmin])
            np.save(filepath + "xlist", xlist[indexmin])
        pool.terminate()

def minimize_target_insequence(epsilon1list, randomizationlist):
    for epsilon in epsilon1list:
        for randomization in randomizationlist:
            minimize_target((epsilon, randomization), N=N, disp=disp, save=save)


time0 = datetime.now()
if __name__ == '__main__':
    minimize_target_insequence(epsilonlist, randomizationlist)
    print("total running time:", datetime.now() - time0)
