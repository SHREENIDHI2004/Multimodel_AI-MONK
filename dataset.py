import os
from PIL import Image
import torch
from torch.utils.data import Dataset


class MultiLabelDataset(Dataset):
    def __init__(self, labels_file, images_dir, transform=None, num_classes=4):
        self.images_dir = images_dir
        self.transform = transform
        self.samples = []
        self.attr_names = None
        self.num_classes = num_classes

        # read labels
        with open(labels_file, 'r') as f:
            lines = [l.strip() for l in f if l.strip()]

        # try to detect header
        first_tokens = lines[0].split()
        # header detected if the second token is not numeric or is contains letters
        if len(first_tokens) > 1 and not all(t in {'0', '1', 'NA'} for t in first_tokens[1:1+num_classes]):
            # treat as header
            self.attr_names = first_tokens[1:1+num_classes]
            data_lines = lines[1:]
        else:
            data_lines = lines

        if self.attr_names is None:
            self.attr_names = [f'Attr{i+1}' for i in range(self.num_classes)]

        # parse
        labels_list = []
        masks_list = []
        pos_counts = torch.zeros(self.num_classes, dtype=torch.long)
        valid_counts = torch.zeros(self.num_classes, dtype=torch.long)

        missing_count = 0
        for ln in data_lines:
            toks = ln.split()
            if len(toks) < 1 + self.num_classes:
                continue
            img_name = toks[0]
            
            # Check if image exists
            img_path = os.path.join(self.images_dir, img_name)
            if not os.path.exists(img_path):
                missing_count += 1
                continue

            attrs = toks[1:1 + self.num_classes]
            lab = []
            mask = []
            for i, a in enumerate(attrs):
                if a == 'NA':
                    lab.append(0)
                    mask.append(0)
                elif a == '1':
                    lab.append(1)
                    mask.append(1)
                    pos_counts[i] += 1
                    valid_counts[i] += 1
                elif a == '0':
                    lab.append(0)
                    mask.append(1)
                    valid_counts[i] += 1
                else:
                    # fallback: treat unknown as NA
                    lab.append(0)
                    mask.append(0)

            self.samples.append(img_name)
            labels_list.append(torch.tensor(lab, dtype=torch.float))
            masks_list.append(torch.tensor(mask, dtype=torch.float))

        if missing_count > 0:
            print(f"Warning: {missing_count} images mentioned in labels file were not found in '{self.images_dir}' and will be skipped.")

        self.labels = labels_list
        self.masks = masks_list
        # store counts for imbalance handling
        self.pos_counts = pos_counts
        self.valid_counts = valid_counts

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_name = self.samples[idx]
        img_path = os.path.join(self.images_dir, img_name)
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx], self.masks[idx]


if __name__ == '__main__':
    # quick smoke test
    ds = MultiLabelDataset('labels.txt', 'images')
    print('Samples:', len(ds))
    print('Attrs:', ds.attr_names)
