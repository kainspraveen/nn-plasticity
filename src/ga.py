import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
import numpy as np
import copy
import random
import matplotlib.pyplot as plt

class SimpleMLP(nn.Module):
    def __init__(self):
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 64)
        self.fc5 = nn.Linear(64, 10)

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = self.fc5(x)
        return F.log_softmax(x, dim=1)

def get_data_loaders(batch_size=64):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return train_loader

class GeneticAlgorithm:
    def __init__(self, pop_size=20, mutation_rate=0.05, mutation_power=0.02, device='cpu'):
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        self.mutation_power = mutation_power
        self.device = device
        self.population = []

    def init_population(self):
        self.population = []
        for _ in range(self.pop_size):
            model = SimpleMLP().to(self.device)
            self.population.append(model)
    
    def mutate(self, model):
        child = copy.deepcopy(model)
        with torch.no_grad():
            for param in child.parameters():
                mask = torch.rand_like(param) < self.mutation_rate
                noise = torch.randn_like(param) * self.mutation_power
                param += mask * noise
        return child

    def crossover(self, parent1, parent2):
        child = copy.deepcopy(parent1)
        with torch.no_grad():
            for p1, p2, c in zip(parent1.parameters(), parent2.parameters(), child.parameters()):
                mask = torch.rand_like(p1) > 0.5
                c.data = torch.where(mask, p1.data, p2.data)
        return child

    def evaluate_fitness(self, model, data_batch, target_batch, criterion):
        model.eval()
        with torch.no_grad():
            output = model(data_batch)
            # Calculate accuracy
            pred = output.argmax(dim=1, keepdim=True)
            correct = pred.eq(target_batch.view_as(pred)).sum().item()
            accuracy = correct / data_batch.size(0)
        return accuracy

    def train(self, generations, train_loader, shuffle_interval=None):
        # targets = train_loader.dataset.targets
        # # Permute them randomly
        # # Note: We are modifying the dataset in-place.
        # train_loader.dataset.targets = targets[torch.randperm(len(targets))]
        # shuffle_points = [0]
        # print("Shuffled data at init")

        criterion = nn.NLLLoss()
        data_iterator = iter(train_loader)
        
        history = []
        shuffle_points = []
        
        print(f"Starting training on {self.device} for {generations} generations.")
        for gen in range(1, generations + 1):
            # Process Shuffle Event
            if shuffle_interval and gen % shuffle_interval == 0:
                print(f"[{gen}] Shuffling ENTIRE dataset targets...")
                if hasattr(train_loader.dataset, 'targets'):
                    # Access the underlying dataset targets
                    targets = train_loader.dataset.targets
                    # Permute them randomly
                    # Note: We are modifying the dataset in-place.
                    train_loader.dataset.targets = targets[torch.randperm(len(targets))]
                    shuffle_points.append(gen)
                else:
                    print(f"Warning: Dataset does not have .targets attribute. Skipping shuffle at gen {gen}.")
                self.init_population()
                print(f"[{gen}] Reinitialized population after shuffle.")

            try:
                data, target = next(data_iterator)
            except StopIteration:
                data_iterator = iter(train_loader)
                data, target = next(data_iterator)

            data, target = data.to(self.device), target.to(self.device)

            # Evaluate population
            fitness_scores = []
            for model in self.population:
                fitness = self.evaluate_fitness(model, data, target, criterion)
                fitness_scores.append(fitness)

            # Sort and Select
            sorted_indices = np.argsort(fitness_scores)[::-1]
            self.population = [self.population[i] for i in sorted_indices]
            best_fitness = fitness_scores[sorted_indices[0]]
            
            history.append(best_fitness)

            print(f"Gen {gen}: Acc={best_fitness:.4f}")

            cutoff = int(self.pop_size * 0.2)
            survivors = self.population[:cutoff]
            new_population = survivors[:] 
            
            while len(new_population) < self.pop_size:
                p1, p2 = random.sample(survivors, 2)
                child = self.crossover(p1, p2)
                child = self.mutate(child)
                new_population.append(child)
            
            self.population = new_population

        return history, shuffle_points

    
    
#     # Load Data (batch size 1000 for stable fitness evaluation)
#     loader = get_data_loaders(batch_size=1000)

#     # Initialize GA
#     ga = GeneticAlgorithm(pop_size=50, mutation_rate=0.01, mutation_power=0.05, device=device)
#     ga.init_population()

#     # Run Training
#     # Set shuffle_targets=True to experiment with randomized labels
#     ga.train(generations=100, train_loader=loader, shuffle_targets=False)