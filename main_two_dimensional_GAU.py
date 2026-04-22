from main import *
from scipy.stats import multivariate_normal


def beam_splitter_mean_cov_q1q2(alpha1, alpha2, r1, r2, theta):
    bs_parameters = torch.tensor([theta, 0, 0, -theta, 0, 0])
    mean_vec = torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float32).reshape(-1, 1)
    V = torch.tensor([[torch.exp(-2 * r1) / 2, 0, 0, 0],
                      [0, torch.exp(2 * r1) / 2, 0, 0],
                      [0, 0, torch.exp(-2 * r2) / 2, 0],
                      [0, 0, 0, torch.exp(2 * r2) / 2]], dtype=torch.float32)
    # first beam splitter
    S1 = beam_splitter_matrix(bs_parameters[0], bs_parameters[1], bs_parameters[2])
    mean_vec = S1 @ mean_vec
    V = torch.mm(S1, torch.mm(V, S1.t()))

    # displacement
    mean_vec = mean_vec + torch.sqrt(torch.tensor([2])) * torch.tensor([alpha1, 0, alpha2, 0],
                                                                       dtype=torch.float32).reshape(-1, 1)

    # last beam splitter
    S2 = beam_splitter_matrix(bs_parameters[3], bs_parameters[4], bs_parameters[5])
    mean_vec = S2 @ mean_vec
    V = torch.mm(S2, torch.mm(V, S2.t()))
    # print("mean_final:",mean_vec)
    # print("V_final:",V)

    meanq1 = torch.real(mean_vec[0, 0])
    meanq2 = torch.real(mean_vec[2, 0])
    mean = [meanq1, meanq2]
    COV = [[V[0, 0], V[0, 2]], [V[2, 0], V[2, 2]]]

    return mean, COV


def Gaussian_2D_pdf(xlist, ylist, mean, cov):
    rv = multivariate_normal(mean=mean, cov=cov)
    pdf_values = rv.pdf(np.hstack((xlist.reshape(-1, 1), ylist.reshape(-1, 1))))
    return pdf_values


def MLE_estimator(data, r1, r2, theta, xlist, ylist):
    # Sort the matrix rows based on class
    data0 = data[data[:, 2] == 0, :]
    data1 = data[data[:, 2] == 1, :]
    L0 = 0
    for i in range(data0.shape[0]):
        alpha1 = data0[i, 0]
        alpha2 = data0[i, 1]
        mean, cov = beam_splitter_mean_cov_q1q2(alpha1, alpha2, r1, r2, theta)
        L0 = L0 + Gaussian_2D_pdf(xlist, ylist, mean, cov) / data0.shape[0]
    L1 = 0
    for i in range(data1.shape[0]):
        alpha1 = data1[i, 0]
        alpha2 = data1[i, 1]
        mean, cov = beam_splitter_mean_cov_q1q2(alpha1, alpha2, r1, r2, theta)
        L1 = L1 + Gaussian_2D_pdf(xlist, ylist, mean, cov) / data1.shape[0]
    c = np.heaviside(L1 - L0, 1)
    return c


def two_dimensional_GAU_error(data, r1, r2, theta, intlimit=10):
    error = 0
    for i in range(data.shape[0]):
        timestart = datetime.now()
        alpha1 = data[i, 0]
        alpha2 = data[i, 1]
        c = data[i, 2].detach().numpy()
        mean, cov = beam_splitter_mean_cov_q1q2(alpha1, alpha2, r1, r2, theta)

        def f(pos):
            q1 = pos[0]
            q2 = pos[1]
            prob = Gaussian_2D_pdf(q1, q2, mean, cov)
            istrue = (MLE_estimator(data, r1, r2, theta, q1, q2) - c) ** 2
            return prob * istrue

        integral = monte_carlo_integration_2D(f, int(1e7), -intlimit, intlimit, -intlimit, intlimit)
        print(i, integral)
        error = error + integral

    return error / data.shape[0]