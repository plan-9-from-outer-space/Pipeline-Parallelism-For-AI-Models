
# 0. Imports
import time
import torch
import torch.nn as nn
import torch.optim as optim

# 1. Hyperparameters
BATCH_SIZE = 32
HIDDEN_DIM = 128    # Hidden layer size
TOTAL_LAYERS = 16   # Depth
STEPS = 50          # Training loop passes

# 2. Split the NN into two parts:
# 
# As we can see, pipeline stages aren't always identical.
# Part 2 (the last part) contains the model head.
# In a transformer, the first stage has an Embedding/Input layer,
# the middle stage has Transformer/MLP blocks, and the
# last stage has the Classifier head.

class Part1 (nn.Module):

    def __init__ (self, dim, depth):
        super().__init__()
        layers = []
        for _ in range (depth // 2):
            layers.append (nn.Linear (dim, dim))
            layers.append (nn.ReLU ())
        self.net = nn.Sequential (*layers)

    def forward (self, x):
        # All parts except the last just return the last layer's output
        return self.net (x)


class Part2 (nn.Module):

    def __init__ (self, dim, depth):
        super().__init__()
        layers = []
        for _ in range (depth // 2):
            layers.append (nn.Linear (dim, dim))
            layers.append (nn.ReLU ())
        # Add the classification head
        layers.append (nn.Linear (dim, 2))  # assuming 2 classes
        self.net = nn.Sequential (*layers)
        # The loss function is only needed by the last part of the NN
        self.loss_fn = nn.CrossEntropyLoss ()

    def forward(self, x, targets):
        logits = self.net (x)
        # The last part returns the loss
        return self.loss_fn (logits, targets)


# 3. Setup

# Use a random number seed for consistent results.
torch.manual_seed(42)

# Device setup
cuda = False
if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
    cuda = True

if cuda:  # GPU's
    part1 = Part1 (HIDDEN_DIM, TOTAL_LAYERS).to(torch.cuda.device(0))
    part2 = Part2 (HIDDEN_DIM, TOTAL_LAYERS).to(torch.cuda.device(1))
else:     # CPU's
    part1 = Part1 (HIDDEN_DIM, TOTAL_LAYERS)
    part2 = Part2 (HIDDEN_DIM, TOTAL_LAYERS)

# IMPORTANT: The optimizer must track model parameters from ALL parts of the NN.
# Use 'list()' to join the two parameter lists, because they are generators, and can't be concatenated.
optimizer = optim.Adam (list(part1.parameters()) + list(part2.parameters()), lr=0.001)

# Generate random inputs and targets (labels)
if cuda:
    fixed_input = torch.randn (BATCH_SIZE, HIDDEN_DIM).to(torch.cuda.device(0)) # GPU 1
    fixed_target = torch.randint (0, 2, (BATCH_SIZE,)).to(torch.cuda.device(1)) # GPU 2
else:
    fixed_input = torch.randn (BATCH_SIZE, HIDDEN_DIM)
    fixed_target = torch.randint (0, 2, (BATCH_SIZE,))


# 4. Training Loop
print("--- Training Manual Split (Bridge to Distributed) ---")
start_time = time.time()
part1.train()  # Initialize NN's to training mode
part2.train()

for step in range (STEPS):
    # Initialize the gradients to zero.
    optimizer.zero_grad()

    # --- FORWARD PASS ---

    # Call part 1
    hidden = part1 (fixed_input)

    # In Pipeline Parallelism (PP), we'd send 'hidden' to the next GPU here.
    if cuda:
        hidden = hidden.to(torch.cuda.device(1))
    
    # We must ensure 'hidden' is ready to receive gradients later.
    # retain_grad() for inspection: in PP, this is what we'd send backward.
    # Without it, hidden.grad() would return None.

    # Note: The .grad attribute of a Tensor that is not a leaf Tensor is being accessed. 
    # Its .grad attribute won't be populated during autograd.backward(). If you indeed want 
    # the .grad field to be populated for a non-leaf Tensor, use .retain_grad() on the 
    # non-leaf Tensor. If you access the non-leaf Tensor by mistake, make sure you access 
    # the leaf Tensor instead. See github.com/pytorch/pytorch/pull/30531 for more information.
    
    hidden.retain_grad()        # Is this is not done, then part 1 will not learn.
    # hidden = hidden.detach()  # This will prevent part 1 from learning.

    # Call part 2
    loss = part2 (hidden, fixed_target)

    # --- BACKWARD PASS ---

    """
    loss.backward() backpropagates through both parts automatically.
    PyTorch's autograd maintains the computation graph across the forward pass:
    hidden = part1(fixed_input) → graph includes part1
    hidden = hidden.to(device(1)) → .to() is part of the graph
    loss = part2(hidden, fixed_target) → graph extends through part2
    loss.backward() → backpropagates through the entire graph:
    Computes gradients for part2's parameters
    Computes hidden.grad (input gradient to part2)
    Continues back through .to() operation
    Computes gradients for part1's parameters
    The graph connects automatically because:
    hidden from part1() has requires_grad=True,
    since outputs from modules with trainable parameters
    automatically require gradients, and
    .to() operations preserve the graph connection
    The optimizer tracks both parts' parameters
    """

    loss.backward()
    # The distributed version (in schedule.py) manually handles
    # hidden.grad because it's split across processes; in a single
    # process, autograd handles gradients automatically.
    # Because we called .retain_grad(), we can now see hidden.grad.
    # In PP, this is the tensor we 'send_backward' to Rank 0.
    if step == 99999:  # Print only once
        # Print names and tensors directly from state_dict
        for layer_name, weight_tensor in part1.state_dict().items():
            print(f"Before optimizer, Layer: {layer_name}")
            print(weight_tensor, weight_tensor.shape)
            break
        print(hidden.requires_grad, hidden.grad is not None, "\n", hidden.grad, hidden.shape, hidden.grad.shape)
    optimizer.step()
    if step == 0:  # Print only once
        # Print layer names and tensors directly from state_dict
        # for layer_name, weight_tensor in part1.state_dict().items():
        #     print(f"After optimizer, Layer: {layer_name}")
        #     print(weight_tensor, weight_tensor.shape)
        #     break
        print(hidden.requires_grad, hidden.grad is not None, "\n", hidden.grad, hidden.shape, hidden.grad.shape)
    if step % 5 == 0:
        print (f"Step {step:02d} | Loss: {loss.item():.6f}")

duration = time.time() - start_time
print(f"Final Loss: {loss.item():.6f} | Time: {duration:.3f}s")
