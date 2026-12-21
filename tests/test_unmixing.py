import numpy as np

from _test_data import make_synthetic_membrane_nuclei
from picasso.unmixing import compute_unmixing_matrix, img_as_float


def test_cells3d_unmixing():
    membrane, nuclei = make_synthetic_membrane_nuclei(shape=(256, 256), seed=3)
    # Quantize to uint16 to exercise picasso.unmixing.img_as_float scaling as well
    raw_u16 = np.rint(np.stack([membrane, nuclei]) * 65535.0).astype(np.uint16)
    initial = img_as_float(raw_u16)

    # make up a mixing matrix
    mixing_matrix = np.array([[1.0, 0.6], [0.7, 1.0]])
    mixed = np.einsum("ij,jkl->ikl", mixing_matrix, initial)

    # Use quantile=0.0 to include all valid pixels because the test image is small;
    # use built-in pure-NumPy downscaling instead of skimage.transform.downscale_local_mean
    mat_iters = compute_unmixing_matrix(
        list(mixed),
        downscale=2,
        verbose=True,
        return_iters=True,
        max_iters=100,
        quantile=0.0,
    )
    unmixing_matrix = mat_iters[-1]

    print("Computed unmixing matrix:")
    print(unmixing_matrix)

    expected_matrix = np.array([[1.0, -0.6], [-0.7, 1.0]])
    np.testing.assert_allclose(unmixing_matrix, expected_matrix, atol=0.1)
