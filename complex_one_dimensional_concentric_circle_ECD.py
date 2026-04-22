import torch

from main import *

datatype = "complex_one_dimensional_concentric_circle_eclipse"
entangle = "UEMR"
n_constraint = 1.0
Nt = 40
depth = 50
N = 10000  # number of training steps
Nr = 10  # number of randomization
disp = True
save = False
radius0 = 0.0
epsilonlist = [0.1]
randomizationlist = np.arange(Nr)
disp_frequency = 10
save_frequency = 10
n_coefficient = 50


def penalty(n, n_constraint, ncoefficient):
    n_constraint = torch.tensor(n_constraint, dtype=torch.float64)
    ncoefficient = torch.tensor(ncoefficient)
    penalty1 = ncoefficient * (n - n_constraint) ** 2
    # penalty2 = ncoefficient / (1 + torch.exp(-5 * (n - n_constraint)))
    return penalty1


def target(x, data):
    result = total_error_complex_displacement_onemode_mulstate(data=data, parameters=x, depth=depth, Nt=Nt,entangle=entangle)
    n_input = result[1]
    return result[0] + penalty(n_input, n_constraint, n_coefficient), n_input, result[2]


def minimize_target(epsilon_randomization, N=N, disp=disp, save=save):
    epsilon = epsilon_randomization[0]
    randomization = epsilon_randomization[1]
    delta0 = 0
    delta1 = (1 / 4) * np.pi
    data = data_lissajous_curve(delta0, delta1, A0=0, A1=epsilon, ndata0=1, ndata1=50)
    n_data = data.shape[0]
    time1 = datetime.now()
    np.random.seed()
    std_dev = np.sqrt(n_constraint / (2 * depth) / 2)
    alphas = np.random.randn(4 * depth) * std_dev
    betas = np.random.uniform(-np.pi, np.pi, 4 * depth)
    x = np.concatenate((alphas, betas))
    x = torch.tensor(x, requires_grad=True)
    optimizer = torch.optim.Adam([x], lr=0.05)
    errorlist = []
    inputenergylist = []
    inputstatelist = []
    xlist = []
    scheduler = StepLR(optimizer, step_size=1000, gamma=0.5)
    n_flag = 0
    for nitern in range(N):
        loss, inputenergy, inputstate = target(x, data)
        loss.backward()
        # torch.nn.utils.clip_grad_norm_(x, 0.01)
        optimizer.step()
        optimizer.zero_grad()

        # save the training data
        error = loss.clone()
        inputenergylist.append(inputenergy.detach().item())
        errorlist.append((error.detach().item() -
                          penalty(inputenergylist[nitern], n_constraint, n_coefficient).detach().item()))
        inputstatelist.append(inputstate.detach().numpy())
        xlist.append(x.detach().numpy())

        if (nitern % save_frequency == 0 or nitern == N - 1) and save:
            filepath = "Data/Training/QQ_circuit_" + datatype + \
                       "_entangle=%s_ndata=%s_Nt=%s_depth=%s_n=%s_N=%s_radius0=%s_radius1=%s_randomization=%s_" % \
                       (entangle, n_data, Nt, depth, n_constraint, N, radius0, epsilon, randomization)
            indexmin = np.argmin(errorlist)
            np.save(filepath + "error", errorlist)
            np.save(filepath + "energy", inputenergylist)
            np.save(filepath + "inputstate", inputstatelist[indexmin])
            np.save(filepath + "xlist", xlist[indexmin])
            np.save(filepath + "data", data)

        # adjust the learning rate
        if optimizer.param_groups[0]['lr'] > 1e-6:
            scheduler.step()

        # display the data
        if nitern > 1 and nitern % disp_frequency == 0 and disp:
            print(
                "epsilon:", epsilon,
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

    print(epsilon, randomization, np.min(errorlist))
    return errorlist, inputenergylist, inputstatelist, xlist


def minimize_target_parallel_randomization(alist, randomizationlist):
    for a in alist:
        pool = Pool()  # Create a Pool with the desired number of processes
        variablelist = [(a, randomization) for randomization in randomizationlist]
        results = pool.map(minimize_target, variablelist)
        # Save the result
        errorminlist = []
        for j in range(Nr):
            errorminlist.append(np.min(results[j][0]))
        index_random = np.argmin(np.array(errorminlist))
        errorlist_epsilon = results[index_random][0]
        inputenergylist_epsilon = results[index_random][1]
        inputstate_epsilon = results[index_random][2]
        xlist_epsilon = results[index_random][3]
        print(a, np.min(errorlist_epsilon))
        if save:
            filepath = "Data/Final/QQ_circuit_" + datatype + \
                       "_Nt=%s_depth=%s_n=%s_N=%s_epsilon=%s_" % \
                       (Nt, depth, n_constraint, N, a)
            indexmin = np.argmin(errorlist_epsilon)
            np.save(filepath + "error", errorlist_epsilon)
            np.save(filepath + "energy", inputenergylist_epsilon)
            np.save(filepath + "inputstate", inputstate_epsilon[indexmin])
            np.save(filepath + "xlist", xlist_epsilon[indexmin])

        pool.terminate()


def minimize_target_insequnce(alist, randomizationlist):
    for randomization in randomizationlist:
        for a in alist:
            minimize_target((a, randomization), N=N, disp=disp, save=save)


if __name__ == '__main__':
    print(
        "datatype:", datatype,
        "entangle:", entangle,
        "a:", epsilonlist,
        "Nt:", Nt,
        "depth:", depth,
        "n_constraint:", n_constraint,
    )

    time0 = datetime.now()
    minimize_target_insequnce(epsilonlist, randomizationlist)
    print("total running time:", datetime.now() - time0)
