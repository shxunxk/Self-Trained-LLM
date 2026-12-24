import torch

torch.manual_seed(42)

a = torch.zeros(2, 3)

b = torch.ones(2, 3)

c = torch.rand(2, 3)

d = torch.randn(2, 3)

e = torch.arange(0, 12)

f = e.reshape(3, 4)

print("Zeros:\n", a)
print("Ones:\n", b)
print("Uniform random:\n", c)
print("Normal random:\n", d)
print("Sequence:\n", e)
print("Reshaped:\n", f)