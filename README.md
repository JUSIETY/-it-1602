# 1602-alter — 간단한 3D SNN

세 핵심 부분만 남겼다.

1. Anatomical Atlas
   - ATLAS_brain_extract.py: 기존 뇌 추출 방식 유지, 백질 메쉬를 보존하고 동일한 world 좌표계(mm)로 추출
   - ATLAS_neuron_build.py: 기존 Sobol / BVH / 피질 두께(2.5mm) 방식 유지
   - generated_positions.npz, regions.json: 기존 100,000개 뉴런 데이터 그대로 복사
   - 기존 Z-Anatomy_WholeBrain.blend는 이 폴더의 상위 폴더에서 읽는다.

2. White Matter Engine
   - white_matter_mesh.npz: 백질 관련 실제 mesh의 정점과 삼각형
   - WHITEMATTER_white_matter_engine.py: mesh의 정점에서 가까운 뉴런을 연결하고 거리 / 고정 속도로 지연 계산
   - white_matter_connections.npz: source, target, delay 배열만 저장
   - 실행 중 스파이크는 지연이 지난 다음 대상 뉴런으로 전달된다.
   - 5 mm/ms의 고정 속도와 1 nA의 고정 입력 전류를 사용한다.
   - 실제 축삭 경로나 수초는 모델링하지 않는다. 직선 거리 근사이다.

3. Neuron Engine
   - NEUROENGINE_neuron_engine.py: 기본 LIF, 입력 전류, 막전위, 역치, 발화, 리셋, 2ms 절대불응기
   - 이온, 수초, 시냅스 가소성 및 학습은 제외했다.

## 바로 실행

Python 3, NumPy, SciPy가 필요하다.

    python run.py

백질 연결을 다시 생성:

    python WHITEMATTER_white_matter_engine.py

## 기존 추출된 뇌 모델에서 백질 mesh만 다시 추출

    & "C:\Program Files\Blender Foundation\Blender 5.0\blender.exe" --background --python ATLAS_brain_extract.py -- --input "..\Z-Anatomy_WholeBrain.blend" --mesh-only

--mesh-only는 좌표를 다시 이동하지 않는다.

## 처음부터 전체 뇌 추출을 다시 할 경우

    blender --background --python ATLAS_brain_extract.py -- --input "원본 전체 Z-Anatomy 모델.blend"
    blender --background --python ATLAS_neuron_build.py
    python WHITEMATTER_white_matter_engine.py

전체 뇌를 새로 추출했다면 위치가 달라질 수 있으므로 Atlas와 연결을 재생성해야 한다.
Atlas 생성에는 Blender Python 환경의 NumPy와 SciPy가 필요하다.

검증 결과: 뉴런 100,000개, 백질 mesh 8개, 연결 3,405개, 예제 150ms 동안 실제 전달 발생 확인. 별도 테스트로 2ms 절대불응기 동작 확인.

## 척수 운동 출력 (H1 하체 제어 확장)

기존 anatomical atlas와 뇌 연결 파일은 수정하지 않는다.
원본 백질 NPZ에서 척수 mesh를 추출한 뒤 같은 좌측 대뇌 백질 정점으로 좌표 이동량을 계산했다.

- spinal_cord_mesh.npz: 실제 척수 백질 mesh (원본의 80개 정점, 78개 삼각형)
- spinal_motor.npz: 이 mesh 표면에 배치한 가상 운동 뉴런 1,000개, 그룹 20개
- atlas_with_spinal.npz: 기존 뉴런 100,000개 + 척수 출력 뉴런 1,000개
- regions_with_spinal.json: 새 가상 출력 영역의 region_id=66
- connections_with_spinal.npz: 기존 연결 3,405개 + 연수에서 척수로의 연결 4,000개
- SPINAL_build.py: 위 데이터 생성
- SPINAL_motor_interface.py: 최근 20ms 발화율 평균 → 10개 하체 관절 명령
- SPINAL_snn.py: 3개 엔진 및 척수 출력 연결, 시뮬레이터 없이 테스트 가능
- H1_control.py: Isaac Lab H1에 목표 관절 각도 전달 (상체 기본 자세 유지)

실행 순서:

    python SPINAL_snn.py

Isaac Lab 환경에서:

    python H1_control.py

이 예제는 일정 시간 동안 연수 뉴런에 수동 시험 자극을 주는 것이다.
가상 운동 뉴런의 발화로 관절 명령이 만들어지는 것을 테스트한다.
보행 정책이나 강화학습, 실제 척수 회로는 구현하지 않았다.
Isaac Lab H1 실행은 설치된 환경에서 별도로 검증해야 한다.
