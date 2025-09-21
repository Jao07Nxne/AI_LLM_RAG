import cupy as cp

def test_cuda():
    try:
        # สร้าง array บน GPU
        a = cp.array([1, 2, 3, 4, 5])
        b = cp.array([10, 20, 30, 40, 50])
        c = a + b
        print("CUDA is working! Result:", c)
        return True
    except Exception as e:
        print("CUDA test failed:", e)
        return False

if __name__ == "__main__":
    test_cuda()

