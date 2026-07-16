
import os
import torch
from comms import PipelineComms, init_distributed, destroy_distributed, init_comms


def ping_pong ():
    """
    Send a tensor from device rank 0 to device rank 1 and print to verify.
    """

    init_comms ()
    
    rank, world_size, device = init_distributed ()  # set up the communication

    # Play with the barrier!
    # torch.distributed.barrier() is mainly used to synchronize all processes,
    # forcing them to wait until each has reached the barrier; this effectively
    # makes async distributed code temporarily synchronous at that point.

    # torch.distributed.barrier ()

    print (rank, world_size, device, os.getpid())
    
    comms = PipelineComms (rank, world_size)

    # Forward
    if rank == 0:
        tensor = torch.rand(3).to(device)
        print (f"Rank 0: Sending forward {tensor}")
        comms.send_forward (tensor)
    elif rank == 1:
        # Must know shape in advance!
        shape = (3,)
        received = comms.recv_forward (shape, device)
        print (f"Rank 1: Received forward {received}")

    # Backward
    if rank == 1:
        tensor = torch.rand(3).to(device)
        print (f"Rank 1: Sending backward {tensor}")
        comms.send_backward (tensor)
    elif rank == 0:
        # Must know shape in advance!
        shape = (3,)
        received = comms.recv_backward (shape, device)
        print (f"Rank 0: Received backward {received}")

    # Destroy the process group
    destroy_distributed ()


if __name__ == "__main__":
    # if "OMP_NUM_THREADS" not in os.environ
    print("OMP_NUM_THREADS = ", os.environ["OMP_NUM_THREADS"])
    ping_pong ()
