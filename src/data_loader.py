import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from .utils import tokenize

class Flickr30kDataset(Dataset):
    def __init__(self, root_dir, ann_file, transform=None, word2idx=None, max_length=20):
        self.root_dir = root_dir
        self.transform = transform
        self.word2idx = word2idx
        self.max_length = max_length
        self.captions = []
        self.images = []
        
        # Parse annotations
        # Expected format: image_id.jpg#i\tcaption
        print(f"Loading annotations from {ann_file}")
        with open(ann_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) < 2: continue
                img_id_part = parts[0]
                caption = parts[1]
                
                # Image ID usually format: 1000092795.jpg#0
                img_file = img_id_part.split('#')[0]
                
                self.images.append(img_file)
                self.captions.append(caption)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.root_dir, img_name)
        caption = self.captions[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            # Fallback for missing images if any
            # print(f"Warning: Image not found {img_path}")
            image = Image.new('RGB', (224, 224))

        if self.transform:
            image = self.transform(image)

        # Tokenize caption
        if self.word2idx:
            caption_vec = tokenize(caption, self.word2idx, self.max_length)
            caption_tensor = torch.tensor(caption_vec, dtype=torch.long)
        else:
            caption_tensor = caption

        # Return image, caption
        return image, caption_tensor

def get_transforms():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225])
    ])

def get_data_loader(root_dir, ann_file, word2idx, batch_size=32, max_length=20, num_workers=4):
    transform = get_transforms()
    dataset = Flickr30kDataset(root_dir, ann_file, transform, word2idx, max_length)
    
    # Split 80/20
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, test_loader
