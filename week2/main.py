import cv2
import numpy as np
import time
from collections import deque

# ==============================================================================
# [설정 및 상수 정의]
# ==============================================================================
# 추적할 색상 설정: 'red', 'green', 'blue', 'yellow' 중 선택 가능
TARGET_COLOR = 'red'

# 노이즈 필터링을 위한 최소 물체 면적 (px 단위)
MIN_AREA = 500

# 실시간 HSV 튜닝을 위한 트랙바 사용 여부 (True로 설정 시 트랙바 창 생성)
USE_TRACKBAR = False

# 미리 정의된 색상별 HSV 범위 표
# 형식: {색상명: (Lower_Bound, Upper_Bound)} 또는 빨강의 경우 리스트형
HSV_RANGES = {
    'red': [
        (np.array([0, 120, 70]), np.array([10, 255, 255])),
        (np.array([170, 120, 70]), np.array([180, 255, 255]))
    ],
    'blue': (np.array([100, 150, 50]), np.array([130, 255, 255])),
    'green': (np.array([40, 70, 70]), np.array([80, 255, 255])),
    'yellow': (np.array([20, 100, 100]), np.array([40, 255, 255]))
}


# ==============================================================================
# [핵심 기능 함수 구현]
# ==============================================================================

def create_mask(frame):
    """
    원본 프레임을 HSV 색 공간으로 변환하고 지정한 색상 범위로 마스크를 만듭니다.
    
    Parameters:
    -----------
    frame : np.ndarray
        입력 BGR 이미지 프레임
        
    Returns:
    --------
    mask : np.ndarray
        이진화 마스크 이미지 (1채널, 0 또는 255)
    """
    # 1. BGR 이미지를 HSV 색 공간으로 변환
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # 트랙바가 켜져 있으면 실시간으로 설정된 값을 가져옴
    if USE_TRACKBAR:
        h_low = cv2.getTrackbarPos("H_low", "Mask Tuning")
        s_low = cv2.getTrackbarPos("S_low", "Mask Tuning")
        v_low = cv2.getTrackbarPos("V_low", "Mask Tuning")
        h_high = cv2.getTrackbarPos("H_high", "Mask Tuning")
        s_high = cv2.getTrackbarPos("S_high", "Mask Tuning")
        v_high = cv2.getTrackbarPos("V_high", "Mask Tuning")
        
        lower = np.array([h_low, s_low, v_low])
        upper = np.array([h_high, s_high, v_high])
        mask = cv2.inRange(hsv, lower, upper)
    else:
        # 지정된 타겟 색상 범위 가져오기
        ranges = HSV_RANGES.get(TARGET_COLOR.lower(), HSV_RANGES['red'])
        
        if TARGET_COLOR.lower() == 'red':
            # 빨간색은 0~10 부근과 170~180 부근에 걸쳐 있으므로 두 범위를 합산
            range1, range2 = ranges[0], ranges[1]
            mask1 = cv2.inRange(hsv, range1[0], range1[1])
            mask2 = cv2.inRange(hsv, range2[0], range2[1])
            mask = cv2.bitwise_or(mask1, mask2)
        else:
            # 그 외 단일 범위 색상 처리
            lower, upper = ranges
            mask = cv2.inRange(hsv, lower, upper)
            
    # 자잘한 흰점(노이즈) 제거를 위한 모폴로지 연산 (Opening)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    return mask


def find_objects(mask):
    """
    마스크 이미지에서 윤곽선을 검출하고 면적 필터링을 통해 물체 정보를 추출합니다.
    
    Parameters:
    -----------
    mask : np.ndarray
        이진화 마스크 이미지
        
    Returns:
    --------
    objects : list of tuple
        검출된 물체의 (cx, cy, area, (x, y, w, h)) 리스트
    """
    # 1. 윤곽선(Contours) 검출
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    objects = []
    for contour in contours:
        # 면적(Area) 계산
        area = cv2.contourArea(contour)
        
        # 면적 필터링: 지정된 최소값보다 작은 물체는 무시
        if area < MIN_AREA:
            continue
            
        # 바운딩 박스(Bounding Box) 계산
        x, y, w, h = cv2.boundingRect(contour)
        
        # 중심 좌표 (cx, cy) 계산
        cx = x + w // 2
        cy = y + h // 2
        
        objects.append((cx, cy, int(area), (x, y, w, h)))
        
    return objects


def draw_detection(frame, objects):
    """
    검출된 물체마다 바운딩 박스, 중심점, 중심 좌표를 원본 프레임에 그립니다.
    
    Parameters:
    -----------
    frame : np.ndarray
        그리기를 수행할 원본 프레임 (복사본 생성)
    objects : list of tuple
        검출된 물체 정보 리스트
        
    Returns:
    --------
    draw_frame : np.ndarray
        시각화가 완료된 프레임
    """
    draw_frame = frame.copy()
    
    for cx, cy, area, (x, y, w, h) in objects:
        # 초록색 바운딩 박스 그리기
        cv2.rectangle(draw_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # 빨간색 중심점 그리기
        cv2.circle(draw_frame, (cx, cy), 5, (0, 0, 255), -1)
        
        # 중심 좌표 (cx, cy) 텍스트 표시 (박스 위에 초록색으로 출력)
        coord_text = f"({cx}, {cy})"
        cv2.putText(draw_frame, coord_text, (x, max(y - 8, 15)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
                    
    return draw_frame


def detect(frame):
    """
    색 마스킹, 물체 검출, 좌표 시각화 및 터미널 출력까지의 전체 인식 파이프라인입니다.
    
    Parameters:
    -----------
    frame : np.ndarray
        원본 카메라 입력 프레임
        
    Returns:
    --------
    draw_frame : np.ndarray
        결과가 그려진 원본 프레임
    mask : np.ndarray
        이진 마스크 이미지
    objects : list of tuple
        검출된 물체 정보 리스트
    """
    # 1. 마스크 생성
    mask = create_mask(frame)
    
    # 2. 물체 검출
    objects = find_objects(mask)
    
    # 3. 바운딩 박스 & 중심점 그리기
    draw_frame = draw_detection(frame, objects)
    
    # 4. 검출된 모든 물체에 대해 중심 좌표 및 면적 터미널 출력
    if objects:
        # 여러 물체가 잡히는 경우 한 줄에 깔끔하게 출력
        stats_str = " | ".join([f"중심: ({cx}, {cy}) | 면적: {area}px²" for cx, cy, area, _ in objects])
        print(stats_str)
        
    return draw_frame, mask, objects


def combine_frames(frame, mask):
    """
    원본 프레임과 마스크 프레임을 좌우로 연결하여 하나의 창에 출력할 형태로 합칩니다.
    
    Parameters:
    -----------
    frame : np.ndarray
        BGR 3채널 프레임
    mask : np.ndarray
        1채널 이진 마스크
        
    Returns:
    --------
    combined : np.ndarray
        좌우로 병합된 3채널 프레임
    """
    # 1채널 마스크 이미지를 3채널 BGR 이미지로 변환
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    
    # 좌우로 결합
    combined = np.hstack([frame, mask_bgr])
    return combined


def draw_fps(frame, fps):
    """
    좌상단에 실시간으로 측정된 FPS 값을 표시합니다.
    
    Parameters:
    -----------
    frame : np.ndarray
        FPS를 표시할 대상 프레임
    fps : float
        측정된 FPS 값
        
    Returns:
    --------
    frame : np.ndarray
        FPS가 표시된 프레임
    """
    fps_text = f"FPS: {fps:.1f}"
    # 프레임의 좌상단 (15, 30) 위치에 노란색 텍스트로 FPS 표시
    cv2.putText(frame, fps_text, (15, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    return frame


# ==============================================================================
# [메인 실행 루프]
# ==============================================================================

def main():
    print("====================================================")
    print(" Week 2: Color Object Recognition Starting...")
    print(f" Target Color: {TARGET_COLOR.upper()}")
    print(" Press 'q' on the OpenCV window to exit.")
    print("====================================================")
    
    # 1. 비디오 캡처 초기화 (웹캠 인덱스 0 사용)
    cap = cv2.VideoCapture(0)
    
    # 해상도 640x480으로 고정하여 연산량 및 프레임 레이트 안정화
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("❌ 에러: 카메라(웹캠)를 열 수 없습니다. 연결을 확인하세요.")
        return
        
    # 트랙바 사용 시 초기 윈도우 및 트랙바 등록
    if USE_TRACKBAR:
        cv2.namedWindow("Mask Tuning")
        # 빨강 기준 초기 범위 값
        cv2.createTrackbar("H_low", "Mask Tuning", 0, 180, lambda x: None)
        cv2.createTrackbar("S_low", "Mask Tuning", 120, 255, lambda x: None)
        cv2.createTrackbar("V_low", "Mask Tuning", 70, 255, lambda x: None)
        cv2.createTrackbar("H_high", "Mask Tuning", 10, 180, lambda x: None)
        cv2.createTrackbar("S_high", "Mask Tuning", 255, 255, lambda x: None)
        cv2.createTrackbar("V_high", "Mask Tuning", 255, 255, lambda x: None)

    # FPS 측정을 위한 프레임 타임스탬프 저장용 덱 (최대 30프레임 기록)
    frame_times = deque(maxlen=30)
    
    try:
        while True:
            # 프레임 읽기
            ret, frame = cap.read()
            if not ret:
                print("❌ 프레임을 가져오지 못했습니다. 루프를 종료합니다.")
                break
                
            # 타임스탬프 기록 및 FPS 계산
            current_time = time.time()
            frame_times.append(current_time)
            
            if len(frame_times) > 1:
                fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
            else:
                fps = 0.0
                
            # 물체 인식 파이프라인 실행
            processed_frame, mask, objects = detect(frame)
            
            # FPS 표시
            processed_frame = draw_fps(processed_frame, fps)
            
            # 원본과 마스크 합치기
            combined_view = combine_frames(processed_frame, mask)
            
            # 통합 뷰 출력
            cv2.imshow("Color Object Recognition", combined_view)
            
            # 'q' 키 입력 시 루프 탈출 및 정상 종료
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("👋 사용자가 'q'를 입력하여 프로그램을 종료합니다.")
                break
                
    finally:
        # 자원 정리
        cap.release()
        cv2.destroyAllWindows()
        print("✓ 카메라 및 OpenCV 윈도우 리소스가 성공적으로 정리되었습니다.")


if __name__ == "__main__":
    main()
