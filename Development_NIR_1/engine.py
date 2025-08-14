
import torch
MAX = 999999999999.0

def train_one_epoch(epoch, dataloader, model, optimizer, criterion, device):
    model.train()
    current_loss = 0.0
    for i, (X, y) in enumerate(dataloader):
        X = X.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        y_pred = model(X)
        loss = criterion(y_pred, y)
        loss.backward()
        optimizer.step()
        current_loss += loss.item()
    current_loss /= (i+1)
    print(f'Training for epoch {epoch} has finished, the loss is: {current_loss}')

def validate(epoch, dataloader, model, criterion, device):
    model.eval()
    current_loss = 0.0
    for i, (X, y) in enumerate(dataloader):
        X = X.to(device)
        y = y.to(device)
        y_pred = model(X)
        loss = criterion(y_pred, y)
        current_loss += loss.item()
    current_loss /= (i+1)
    print(f'Validation for epoch {epoch} has finished, the loss is: {current_loss}')
    return current_loss

def train(num_epoch, model_name, model, train_loader, test_loader, optimizer, criterion, device, target):
    best_loss = MAX
    for epoch in range(num_epoch):
        print(f'Starting epoch {epoch}')
        train_one_epoch(epoch, train_loader, model, optimizer, criterion, device)
        current_loss = validate(epoch, test_loader, model, criterion, device)
        if current_loss < best_loss:
            torch.save(model.state_dict(), f'./checkpoint/{model_name}_{target}_best.pt')
            best_loss = current_loss