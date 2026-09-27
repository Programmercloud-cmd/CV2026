import numpy as np
import cv2

from .util import computeBilinerWeights, computeGaussianWeights, invertMatrix2x2


class OpticalFlowLK:

    def __init__(self, winsize, epsilon, iterations):

        self.winsize = winsize
        self.epsilon = epsilon
        self.iterations = iterations

    def compute(self, prevImg, nextImg, prevPts):

        assert prevImg.size != 0 and nextImg.size != 0, "check prevImg and nextImg"
        assert prevImg.shape[0] == nextImg.shape[0], "size mismatch, rows."
        assert prevImg.shape[1] == nextImg.shape[1], "size mismatch, cols."

        N = prevPts.shape[0]
        status = np.ones(N, dtype=int)
        nextPts = np.array(prevPts, dtype=np.float32, copy=True)
        # Signed float derivatives preserve negative gradients; Scharr sums to 32.
        prevDerivx = cv2.Scharr(prevImg, cv2.CV_32F, 1, 0, scale=1 / 32)
        prevDerivy = cv2.Scharr(prevImg, cv2.CV_32F, 0, 1, scale=1 / 32)

        halfWin = np.array([(self.winsize[0] - 1) * 0.5, (self.winsize[1] - 1) * 0.5])
        weights = computeGaussianWeights(self.winsize, 0.3)

        for ptidx in range(N):
            # Subtraction creates a new array and leaves the caller's points intact.
            u0 = prevPts[ptidx] - halfWin

            u = u0
            iu0 = [int(np.floor(u0[0])), int(np.floor(u0[1]))]

            if iu0[0] < 0 or \
                    iu0[0] + self.winsize[0] >= prevImg.shape[1] - 1 or \
                    iu0[1] < 0 or \
                    (iu0[1] + self.winsize[1] >= (prevImg.shape[0] - 1)):
                status[ptidx] = 0
                continue

            bw = computeBilinerWeights(u0)

            bprev = np.zeros((self.winsize[0] * self.winsize[1], 1))
            A = np.zeros((self.winsize[0] * self.winsize[1], 2))
            AtWA = np.zeros((2, 2))
            invAtWA = np.zeros((2, 2))

            for y in range(self.winsize[1]):
                for x in range(self.winsize[0]):
                    gx = int(iu0[0] + x)
                    gy = int(iu0[1] + y)

                    row = y * self.winsize[0] + x
                    # Bilinear sampling uses the same four neighbors for intensity and gradients.
                    bprev[row, 0] = prevImg[gy:gy + 2, gx:gx + 2].ravel() @ bw
                    A[row, 0] = prevDerivx[gy:gy + 2, gx:gx + 2].ravel() @ bw
                    A[row, 1] = prevDerivy[gy:gy + 2, gx:gx + 2].ravel() @ bw
                    AtWA += weights[y, x] * np.outer(A[row], A[row])

            # Flat patches cannot constrain motion, so mark them as untrackable.
            try:
                invAtWA = invertMatrix2x2(AtWA)
            except np.linalg.LinAlgError:
                status[ptidx] = 0
                continue

            ## Estimate the target point with the previous point
            u = u0

            ## Iterative solver
            for j in range(self.iterations):
                iu = [int(np.floor(u[0])), int(np.floor(u[1]))]

                if iu[0] < 0 or iu[0] + self.winsize[0] >= prevImg.shape[1] - 1 \
                        or iu[1] < 0 or iu[1] + self.winsize[1] >= prevImg.shape[0] - 1:
                    status[ptidx] = 0
                    break

                bw = computeBilinerWeights(u)
                AtWbnbp = np.zeros(2)
                for y in range(self.winsize[1]):
                    for x in range(self.winsize[0]):
                        gx = iu[0] + x
                        gy = iu[1] + y

                        row = y * self.winsize[0] + x
                        bnext = nextImg[gy:gy + 2, gx:gx + 2].ravel() @ bw
                        # Accumulate A.T W times the temporal intensity residual.
                        AtWbnbp += weights[y, x] * A[row] * (bnext - bprev[row, 0])

                deltaU = -invAtWA @ AtWbnbp
                u = u + deltaU
                # Stop once the Euclidean length of the update is small enough.
                if np.linalg.norm(deltaU) <= self.epsilon:
                    break

            nextPts[ptidx] = u + halfWin

        return nextPts, status
