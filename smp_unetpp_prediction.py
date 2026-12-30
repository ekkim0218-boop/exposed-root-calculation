import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import pandas as pd
from pathlib import Path
import argparse
from datetime import datetime
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# 설정 상수
IMG_SIZE = 768  # same size as in training
ENCODER = 'resnet34'
ENC_WEIGHTS = None  # trained weights are loaded from the checkpoint
N_CLASSES = 3  # Background(0), Tooth(1), Root(2)

class SMPUNetPlusPlusPredictor:
    def __init__(self, model_path, device='cpu'):
        self.device = torch.device(device)
        
        # SMP를 사용한 UNet++ 모델 생성 (3클래스 분류)
        self.model = smp.UnetPlusPlus(
            encoder_name=ENCODER,
            encoder_weights=ENC_WEIGHTS,
            in_channels=3,
            classes=N_CLASSES,  # Background, Tooth, Root
            activation=None  # 소프트맥스를 직접 적용할 예정
        )
        
        # 모델 로드 (파일이 없거나 구조가 맞지 않으면 중단)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint.get('model_state_dict', checkpoint))
        print(f"모델 로드 성공: {model_path}")
        
        self.model.to(self.device)
        self.model.eval()
        
        # 전처리 변환 (크기 조정과 패딩은 preprocess_image에서 수행)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def preprocess_image(self, image_path):
        """이미지 전처리"""
        image = Image.open(image_path).convert('RGB')
        original_size = image.size  # (width, height)
        
        # 학습과 동일하게 비율을 유지해 긴 변을 IMG_SIZE로 맞추고 정사각형으로 패딩
        width, height = original_size
        scale = IMG_SIZE / max(width, height)
        new_w, new_h = int(round(width * scale)), int(round(height * scale))
        left, top = (IMG_SIZE - new_w) // 2, (IMG_SIZE - new_h) // 2
        canvas = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        canvas[top:top + new_h, left:left + new_w] = cv2.resize(np.array(image), (new_w, new_h))
        input_tensor = self.transform(canvas).unsqueeze(0)  # 배치 차원 추가
        
        return input_tensor, original_size, (top, left, new_h, new_w)
    
    def predict(self, image_path):
        """이미지 예측"""
        input_tensor, original_size, (top, left, new_h, new_w) = self.preprocess_image(image_path)
        
        # 추론
        with torch.no_grad():
            output = self.model(input_tensor.to(self.device))
        probabilities = F.softmax(output, dim=1)
        
        # 패딩 제거 후 원본 크기로 복원
        probabilities = probabilities[:, :, top:top + new_h, left:left + new_w]
        probabilities = F.interpolate(probabilities, size=original_size[::-1], mode='bilinear', align_corners=False)[0]
        
        # 픽셀마다 확률이 가장 높은 클래스를 선택: Background(0), Tooth(1), Root(2)
        label = probabilities.argmax(dim=0).cpu().numpy()
        probabilities = probabilities.cpu().numpy()
        
        return (label == 1).astype(np.uint8), (label == 2).astype(np.uint8), probabilities[1], probabilities[2]
    
    def calculate_pixel_counts(self, tooth_mask, root_mask):
        """픽셀 수 계산"""
        if tooth_mask is None or root_mask is None:
            return 0, 0, 0
        
        tooth_pixels = np.sum(tooth_mask)
        root_pixels = np.sum(root_mask)
        
        # 비율 계산
        if tooth_pixels > 0:
            root_ratio = (root_pixels / tooth_pixels) * 100
        else:
            root_ratio = 0
        
        return tooth_pixels, root_pixels, root_ratio
    
    def visualize_prediction(self, image_path, tooth_mask, root_mask, save_path=None, show_plot=True):
        """예측 결과 시각화"""
        # 원본 이미지 로드
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 마스크를 3채널로 확장
        tooth_mask_3ch = np.stack([tooth_mask * 255, np.zeros_like(tooth_mask), np.zeros_like(tooth_mask)], axis=2)
        root_mask_3ch = np.stack([np.zeros_like(root_mask), root_mask * 255, root_mask * 255], axis=2)
        
        # 마스크 오버레이
        result_image = image.copy()
        result_image = np.clip(result_image + tooth_mask_3ch * 0.5, 0, 255).astype(np.uint8)
        result_image = np.clip(result_image + root_mask_3ch * 0.3, 0, 255).astype(np.uint8)
        
        # 시각화
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 원본 이미지
        axes[0, 0].imshow(image)
        axes[0, 0].set_title('Original Image', fontsize=14, fontweight='bold')
        axes[0, 0].axis('off')
        
        # Tooth 마스크
        axes[0, 1].imshow(tooth_mask, cmap='Reds')
        axes[0, 1].set_title('Tooth Mask', fontsize=14, fontweight='bold')
        axes[0, 1].axis('off')
        
        # Root 마스크
        axes[1, 0].imshow(root_mask, cmap='Blues')
        axes[1, 0].set_title('Root Mask', fontsize=14, fontweight='bold')
        axes[1, 0].axis('off')
        
        # 결과 이미지
        axes[1, 1].imshow(result_image)
        axes[1, 1].set_title('Prediction Result', fontsize=14, fontweight='bold')
        axes[1, 1].axis('off')
        
        # 범례 추가
        legend_elements = [
            mpatches.Patch(color='red', alpha=0.5, label='Tooth'),
            mpatches.Patch(color='blue', alpha=0.5, label='Root')
        ]
        axes[1, 1].legend(handles=legend_elements, loc='upper right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"시각화 결과 저장: {save_path}")
        
        if show_plot:
            plt.show()
        
        return result_image

def process_single_image(predictor, image_path, output_dir=None):
    """단일 이미지 처리"""
    print(f"이미지 처리 중: {image_path}")
    
    try:
        # 예측
        tooth_mask, root_mask, tooth_prob, root_prob = predictor.predict(image_path)
        
        # 픽셀 수 계산
        tooth_pixels, root_pixels, root_ratio = predictor.calculate_pixel_counts(tooth_mask, root_mask)
        
        # 결과 저장
        result = {
            'filename': os.path.basename(image_path),
            'tooth_pixels': tooth_pixels,
            'root_pixels': root_pixels,
            'root_ratio': round(root_ratio, 2)
        }
        
        # 시각화
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            viz_path = os.path.join(output_dir, f"prediction_{os.path.basename(image_path)}.png")
            predictor.visualize_prediction(image_path, tooth_mask, root_mask, viz_path, show_plot=False)
            result['visualization_path'] = viz_path
        
        return result
        
    except Exception as e:
        print(f"이미지 처리 오류 ({image_path}): {e}")
        return {
            'filename': os.path.basename(image_path),
            'error': str(e)
        }

def process_folder(predictor, folder_path, output_dir=None, csv_output=None):
    """폴더 내 모든 이미지 처리"""
    # 지원하는 이미지 확장자
    allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    
    # 이미지 파일 찾기
    image_files = []
    for file in os.listdir(folder_path):
        if Path(file).suffix.lower() in allowed_extensions:
            image_files.append(os.path.join(folder_path, file))
    
    print(f"처리할 이미지 파일 수: {len(image_files)}")
    
    # 각 이미지 처리
    results = []
    for i, image_path in enumerate(image_files, 1):
        print(f"처리 중 ({i}/{len(image_files)}): {os.path.basename(image_path)}")
        result = process_single_image(predictor, image_path, output_dir)
        results.append(result)
    
    # 결과를 DataFrame으로 변환
    df = pd.DataFrame(results)
    
    # CSV 저장
    if csv_output:
        df.to_csv(csv_output, index=False, encoding='utf-8-sig')
        print(f"결과 저장: {csv_output}")
    
    # 요약 통계 출력
    print("\n" + "="*60)
    print("예측 결과 요약")
    print("="*60)
    
    # 오류가 없는 결과만 필터링
    valid_results = df[df['error'].isna()] if 'error' in df.columns else df
    
    if len(valid_results) > 0:
        print(f"성공적으로 처리된 이미지: {len(valid_results)}개")
        print(f"평균 Tooth 픽셀 수: {valid_results['tooth_pixels'].mean():.0f}")
        print(f"평균 Root 픽셀 수: {valid_results['root_pixels'].mean():.0f}")
        print(f"평균 Root 비율: {valid_results['root_ratio'].mean():.2f}%")
        
        # 상태 분류
        def classify_status(ratio):
            if ratio < 5:
                return "양호"
            elif ratio < 15:
                return "관리필요"
            elif ratio < 30:
                return "주의"
            else:
                return "위험"
        
        valid_results['status'] = valid_results['root_ratio'].apply(classify_status)
        status_counts = valid_results['status'].value_counts()
        
        print("\n상태 분류:")
        for status, count in status_counts.items():
            print(f"  {status}: {count}개")
    
    return df

def main():
    parser = argparse.ArgumentParser(description='SMP UNet++ 모델을 사용한 치아/치근 예측')
    parser.add_argument('--model_path', type=str, 
                       default='models/unetpp_fold5_best_best.pth',
                       help='UNet++ 모델 파일 경로')
    parser.add_argument('--input_folder', type=str, 
                       default='Test_images',
                       help='입력 이미지 폴더 경로')
    parser.add_argument('--output_dir', type=str, 
                       default='prediction_visualizations',
                       help='시각화 결과 저장 디렉토리')
    parser.add_argument('--csv_output', type=str, 
                       default='smp_unetpp_prediction_results.csv',
                       help='CSV 결과 파일명')
    parser.add_argument('--device', type=str, default='cpu',
                       help='사용할 디바이스 (cpu/cuda)')
    
    args = parser.parse_args()
    
    # 모델 로드
    try:
        predictor = SMPUNetPlusPlusPredictor(args.model_path, args.device)
    except Exception as e:
        print(f"모델 로드 실패: {e}")
        return
    
    # 폴더 처리
    if os.path.isdir(args.input_folder):
        process_folder(predictor, args.input_folder, args.output_dir, args.csv_output)
    else:
        print(f"입력 폴더를 찾을 수 없습니다: {args.input_folder}")

if __name__ == "__main__":
    main() 