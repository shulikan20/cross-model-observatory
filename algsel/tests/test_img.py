import os, sys, torch, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
P = os.path.join(os.path.dirname(__file__), "..", "data", "mnist.npz")
@pytest.mark.skipif(not os.path.exists(P), reason="MNIST not downloaded")
def test_patch_and_drive_sets():
    import img_race as I
    X, Y = I.data()["test"]; assert X.view(-1, 14, 14)[:, :2, :2].std() < 0.02        # the corner is empty in nearly all digits
    a, b = I.ImgDrive(2, 1.0, 1024).h
    for x, y, c in (a, b): assert abs((y * c).mean()) < 1e-6 and abs(y.mean()) < 1e-6 and torch.allclose(x[:, 0], c)
