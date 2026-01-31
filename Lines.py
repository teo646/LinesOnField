import torch

class Lines:
    def __init__(self, lines, max_length=100):
        self.lines = lines
        self.max_length = max_length
        self.device = lines.device

    def redistribute_points(self):
        """
        각 polyline의 점 수를 유지하면서 점들의 위치를 일정 간격으로 재조정.
        w는 그대로 1로 유지됨.
        """
        if self.lines.numel() == 0:
            return
        
        num_polylines, NUM_POINTS, _ = self.lines.shape

        # 실제 공간 좌표만 사용 (x,y,z)
        xyz = self.lines[:, :, :3]

        # segment 벡터 (B, N-1, 3)
        diffs = xyz[:, 1:, :] - xyz[:, :-1, :]

        # segment 길이 (B, N-1)
        dists = torch.linalg.norm(diffs, dim=2)

        # 누적 아크 길이 (B, N)
        cumdist = torch.cat(
            [torch.zeros((num_polylines, 1), device=self.device), torch.cumsum(dists, dim=1)],
            dim=1
        )

        total_len = cumdist[:, -1:]  # (B,1)

        new_len = torch.minimum(total_len, torch.tensor(self.max_length, device=self.device))

        # 새로운 점들의 위치 (등간격) (B, N)
        new_pos = torch.linspace(0, 1, NUM_POINTS, device=self.device).unsqueeze(0) * new_len

        # 각 new_pos가 속한 segment 찾기 (B, N)
        idx = torch.searchsorted(cumdist, new_pos, right=True) - 1
        idx = torch.clamp(idx, 0, NUM_POINTS - 2)

        # seg 시작점 (B, N, 3)
        seg_start = torch.gather(xyz, 1, idx.unsqueeze(-1).expand(-1, -1, 3))

        # seg 벡터 (B, N, 3)
        seg_vec = torch.gather(diffs, 1, idx.unsqueeze(-1).expand(-1, -1, 3))

        # seg 길이 (B, N)
        seg_len = torch.gather(dists, 1, idx)

        seg_offset = new_pos - torch.gather(cumdist, 1, idx)  # (B, N)
        ratio = (seg_offset / (seg_len + 1e-8)).unsqueeze(-1)  # (B, N, 1)

        # 보간 결과 (B, N, 3)
        resampled_xyz = seg_start + seg_vec * ratio

        # 마지막 좌표 w=1 추가
        self.lines[..., 0:3] = resampled_xyz

    def advect(self, vector_field: torch.Tensor, dt: float):
        """
        vector_field: (3, nz, ny, nx), vector_field[0] = u, [1] = v, [2] = w
        dt: float
        """
        if self.lines.numel() == 0:
            return

        nz, ny, nx = vector_field.shape[1], vector_field.shape[2], vector_field.shape[3]

        # 실제 공간 좌표만 사용
        xyz = self.lines[..., :3]  # (N,P,3)
        x = xyz[..., 0]
        y = xyz[..., 1]
        z = xyz[..., 2]

        # periodic index 적용
        x0 = torch.floor(x).long() % nx
        y0 = torch.floor(y).long() % ny
        z0 = torch.floor(z).long() % nz
        x1 = (x0 + 1) % nx
        y1 = (y0 + 1) % ny
        z1 = (z0 + 1) % nz

        sx = x - torch.floor(x)
        sy = y - torch.floor(y)
        sz = z - torch.floor(z)

        # ===== trilinear interpolation =====
        def trilerp(field):
            c000 = field[z0, y0, x0]
            c100 = field[z0, y0, x1]
            c010 = field[z0, y1, x0]
            c110 = field[z0, y1, x1]
            c001 = field[z1, y0, x0]
            c101 = field[z1, y0, x1]
            c011 = field[z1, y1, x0]
            c111 = field[z1, y1, x1]

            c00 = c000 * (1 - sx) + c100 * sx
            c01 = c001 * (1 - sx) + c101 * sx
            c10 = c010 * (1 - sx) + c110 * sx
            c11 = c011 * (1 - sx) + c111 * sx

            c0 = c00 * (1 - sy) + c10 * sy
            c1 = c01 * (1 - sy) + c11 * sy

            return c0 * (1 - sz) + c1 * sz

        u = trilerp(vector_field[0])
        v = trilerp(vector_field[1])
        w = trilerp(vector_field[2])

        # 좌표 업데이트
        self.lines[..., 0] = x + u * dt
        self.lines[..., 1] = y + v * dt
        self.lines[..., 2] = z + w * dt

        self.redistribute_points()

    def get_drawing_polylines(self, resolution=(360, 270)):
        '''
        resolution: (width, height)
        return: list of polylines

        반복 경계의 경우, 우측으로 나간 line은 좌측으로 들어와야 하고 상단으로 나간 line은 하단으로 들어와야 한다.
        이를 위해서 어디서 line이 끊기는지를 새로 계산한다. 
        '''
        
        drawing_polylines = []
        res_tensor = torch.tensor((resolution[1], resolution[0]))  # (W,H) → 텐서로 변환
        for poly in self.lines:
            polyline = []
            prev_div = None  # 이전 점이 속한 cell 기록
            
            for point in poly:
                point = point.cpu()
                
                # (x,y) 좌표 → 어떤 cell인지 계산
                div = (point // res_tensor).tolist()
                
                # polyline이 끊어져야 하는 경우
                if prev_div is not None and div != prev_div:
                    if polyline:  # 지금까지 모인 점 저장
                        drawing_polylines.append(polyline)
                    polyline = []
                
                # 현재 cell 내부 좌표 (잔여 좌표)
                local_point = (point % res_tensor).tolist()
                polyline.append(local_point)
                
                prev_div = div
            
            if polyline:  # 마지막 잔여 선분 처리
                drawing_polylines.append(polyline)
        return drawing_polylines


    
