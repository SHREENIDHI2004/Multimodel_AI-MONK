import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def save_model(model, path):
    torch.save(model.state_dict(), path)
    print(f'Model saved to {path}')


def plot_loss(losses, path):
    plt.figure(figsize=(8,4))
    plt.plot(losses, label='training_loss')
    plt.xlabel('iteration_number')
    plt.ylabel('training_loss')
    plt.title('Aimonk_multilabel_problem')
    plt.grid(True)
    plt.savefig(path)
    print(f'Loss plot saved to {path}')


def save_checkpoint(state, is_best, checkpoint_path='checkpoint.pth', best_path='best_model.pth'):
    torch.save(state, checkpoint_path)
    if is_best:
        torch.save(state['model_state_dict'], best_path)
        print(f'Best model saved to {best_path}')
