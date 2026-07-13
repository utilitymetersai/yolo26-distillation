import torch
from ultralytics.cfg import DEFAULT_CFG 
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics import YOLO
import torch.nn.functional as F

class DistillationTrainer(DetectionTrainer):
    """
    Custom Trainer for Channel-Wise Knowledge Distillation (CWD).
    Trains a student model to mimic the feature activations of a larger teacher model.
    """
    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        if overrides is None:
            overrides = {}
            
        # Extract teacher model path, default to yolov8l.pt if not provided
        teacher_path = overrides.pop('teacher_weights', 'yolov8l.pt')
            
        super().__init__(cfg, overrides, _callbacks)
        
        # 1. Load the Teacher model
        self.teacher = YOLO(teacher_path).model
        self.teacher.to(self.device)
        
        # Set to evaluation mode (no training/gradient updates for the teacher)
        self.teacher.eval() 
        
        # Disable gradients for the teacher to save memory and compute
        for param in self.teacher.parameters():
            param.requires_grad = False

    def train_step(self, batch):
        """Overrides the default training step to include distillation loss."""
        batch = self.preprocess_batch(batch)
        self.optimizer.zero_grad()
        
        # 1. Get Student and Teacher predictions
        preds_student = self.model(batch['img'])
        with torch.no_grad():
            preds_teacher = self.teacher(batch['img'])
            
        # 2. Calculate standard YOLO loss
        loss, loss_items = self.loss(preds_student, batch)
        
        # 3. Calculate Distillation Loss
        dist_loss = self.calculate_distillation_loss(preds_student, preds_teacher)
        
        # Combine losses (alpha controls the weight of the distillation loss)
        alpha = 0.5
        total_loss = loss + (alpha * dist_loss)

        # 4. Add distillation loss to logging items
        dist_loss_detached = dist_loss.detach().clone().view(1)
        loss_items = torch.cat((loss_items, dist_loss_detached))
        
        # 5. Backpropagation and optimizer step
        self.scaler.scale(total_loss).backward()
        self.optimizer_step()
        
        return total_loss, loss_items

    def calculate_distillation_loss(self, preds_student, preds_teacher):
        """
        Channel-Wise Distillation (CWD) implementation.
        Compares spatial feature maps of Student and Teacher models.
        """
        dist_loss = 0.0
        T = 3.0 # Distillation Temperature
        
        # Handle tuple or list outputs depending on the YOLO architecture version
        if isinstance(preds_student, tuple):
            student_out = preds_student[1] if isinstance(preds_student[1], list) else preds_student[0]
            teacher_out = preds_teacher[1] if isinstance(preds_teacher[1], list) else preds_teacher[0]
        elif isinstance(preds_student, list):
            student_out = preds_student
            teacher_out = preds_teacher
        else:
            student_out = [preds_student]
            teacher_out = [preds_teacher]
            
        # Iterate over detection scales (typically P3, P4, P5)
        for ps, pt in zip(student_out, teacher_out):
            B, C, H, W = ps.shape
            
            # 1. Flatten spatial dimensions (H, W) into a single vector
            ps_flat = ps.view(B, C, -1)
            pt_flat = pt.view(B, C, -1)
            
            # 2. Apply Softmax with Temperature scaling
            # Student requires LogSoftmax for KL Divergence in PyTorch
            student_log_prob = F.log_softmax(ps_flat / T, dim=2)
            teacher_prob = F.softmax(pt_flat / T, dim=2)
            
            # 3. Calculate KL Divergence
            batch_loss = F.kl_div(student_log_prob, teacher_prob, reduction='batchmean')
            
            # Scale gradient by T^2 (standard Knowledge Distillation practice)
            dist_loss += batch_loss * (T * T)
            
        return dist_loss / len(student_out)

if __name__ == "__main__":
    # Updated paths reflecting the locally generated dataset configuration
    DATA_YAML = r"C:\Users\Igor_\OneDrive\Desktop\GitMeters\data\data.yaml"
    STUDENT_MODEL = r"C:\Users\Igor_\OneDrive\Desktop\yolo_transf\yolo26n.pt"
    TEACHER_MODEL = r"C:\Users\Igor_\OneDrive\Desktop\MD_YOLO_mixed_scor_ser_v1_2026\MD_YOLO_mixed_scor_ser_v1_2026.pt"
    PROJECT_DIR = r"C:\Users\Igor_\OneDrive\Desktop\GitMeters\runs"
    
    overrides = {
        'data': DATA_YAML,
        'model': STUDENT_MODEL, 
        'teacher_weights': TEACHER_MODEL,
        'epochs': 300, 
        'batch': 64,
        'imgsz': 640,  # Target edge deployment size
        'workers': 4,
        'project': PROJECT_DIR,
        'name': "train_distilled_yolo26"
    }

    print("Starting YOLO26 distillation pipeline...")
    trainer = DistillationTrainer(overrides=overrides)
    trainer.train()