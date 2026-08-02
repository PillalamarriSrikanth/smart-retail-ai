from dataset import train_loader, classes

images, labels = next(iter(train_loader))

print("Batch Shape:", images.shape)
print("Labels:", labels[:10])

print("\nClasses:")

for i, name in enumerate(classes):
    print(i, name)