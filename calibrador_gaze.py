"""
Calibrador de olhar para o gaze tracker com MediaPipe + solvePnP.

Ridge com prior físico: a resposta dos olhos é aprendida na calibração, e o efeito da
cabeça (rotação, posição e distância) parte da geometria da tela. Assim, uma calibração
com a cabeça quase parada ainda tem um palpite razoável para a cabeça em movimento.
Quando a calibração traz variação real de postura, os dados corrigem esse palpite.

Depende apenas de numpy. Vale para o modo HIBRIDO: o modelo sempre usa cabeça e olhos.
"""
from dataclasses import dataclass, asdict
import json

import numpy as np

# Escala do modelo 3D do solvePnP do script: 450 unidades entre os cantos externos ≈ 90 mm.
MM_POR_UNIDADE = 0.2
N_FEATURES = 13


@dataclass(frozen=True)
class AmostraOlhar:
    """Sinais crus de um instante, antes de curvas, ganhos ou pesos manuais."""
    yaw: float      # graus, positivo = direita da tela
    pitch: float    # graus, positivo = para cima
    iris_x: float   # saída de calcular_deslocamento_iris
    iris_y: float
    nx: float       # posição do nariz normalizada: tvec_x / tvec_z
    ny: float       # tvec_y / tvec_z
    z_mm: float     # distância aproximada da câmera


def amostra_de_pose(pitch, yaw, iris_x, iris_y, tvec):
    """Monta a amostra a partir das saídas atuais do script.

    O modelo 3D do script faz o solvePnP devolver tz < 0. Por isso usamos as razões
    tx/tz e ty/tz, que não mudam com essa inversão, e o valor absoluto de tz.
    """
    tx, ty, tz = (float(v) for v in np.ravel(tvec)[:3])
    tz = tz if abs(tz) > 1e-9 else 1e-9
    return AmostraOlhar(float(yaw), float(pitch), float(iris_x), float(iris_y),
                        tx / tz, ty / tz, abs(tz) * MM_POR_UNIDADE)


def _vetor(a):
    return [a.yaw, a.pitch, a.iris_x, a.iris_y, a.nx, a.ny, a.z_mm]


class CalibradorOlhar:
    LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)

    def __init__(self, largura_px, altura_px, largura_mm, altura_mm,
                 camera_acima_mm=8.0, forca_prior=0.05):
        """largura_mm/altura_mm: área visível da tela. camera_acima_mm: câmera acima do topo."""
        self.W, self.H = float(largura_px), float(altura_px)
        self.ppm_x = self.W / float(largura_mm)
        self.ppm_y = self.H / float(altura_mm)
        self.camera_acima_mm = float(camera_acima_mm)
        self.forca_prior = float(forca_prior)
        self.limpar()

    def limpar(self):
        self._X, self._Y, self._grupos = [], [], []
        self.calibrado = False
        self.relatorio = {}

    # ─── Coleta ──────────────────────────────────────────────────────────
    def adicionar(self, amostra, alvo_xy, grupo=None):
        """`grupo` identifica o alvo. Amostras do mesmo alvo saem juntas na validação cruzada."""
        self._X.append(_vetor(amostra))
        self._Y.append([float(alvo_xy[0]), float(alvo_xy[1])])
        self._grupos.append(len(self._grupos) if grupo is None else grupo)

    # ─── Features ────────────────────────────────────────────────────────
    def _referencia(self, X, Y):
        self.c = np.median(X, axis=0)
        self.esc_olho = np.maximum(X[:, 2:4].std(axis=0), 1e-6)
        self.esc_cab = np.maximum(X[:, :2].std(axis=0), 2.0)   # evita inflar balanço pequeno
        camera = np.array([self.W / 2, -self.camera_acima_mm * self.ppm_y])
        ppm = np.array([self.ppm_x, self.ppm_y])
        cabeca_px = camera + self.c[4:6] * self.c[6] * ppm
        self.prior_dist = (Y.mean(axis=0) - cabeca_px) / self.W

    def _features(self, X):
        """Devolve (Phi_x, Phi_y). Alvos e termos físicos ficam em frações da largura."""
        c = self.c
        e1 = (X[:, 2] - c[2]) / self.esc_olho[0]
        e2 = (X[:, 3] - c[3]) / self.esc_olho[1]
        dy = np.radians(X[:, 0] - c[0])
        dp = np.radians(X[:, 1] - c[1])
        hy = (X[:, 0] - c[0]) / self.esc_cab[0]
        hp = (X[:, 1] - c[1]) / self.esc_cab[1]
        z, z0 = X[:, 6], c[6]
        r = z / z0              # a mesma rotação varre mais tela quando se está mais longe

        cab_x = z * np.tan(dy) * self.ppm_x / self.W
        cab_y = -z * np.tan(dp) * self.ppm_y / self.W
        pos_x = (X[:, 4] * z - c[4] * z0) * self.ppm_x / self.W
        pos_y = (X[:, 5] * z - c[5] * z0) * self.ppm_y / self.W

        comuns = [np.ones(len(X)), r * e1, r * e2, r * e1**2, r * e2**2, r * e1 * e2]
        fim = [r - 1.0, hy * e1, hp * e2, hp * e1, hy * e2]
        return (np.column_stack(comuns + [cab_x, pos_x] + fim),
                np.column_stack(comuns + [cab_y, pos_y] + fim))

    def _penalidades(self, lam):
        fp = self.forca_prior
        pen = np.array([0.0, 1e-7, 1e-7,
                        lam, lam, lam,                 # curvatura dos olhos
                        fp, fp, fp,                    # física: cabeça, posição, distância
                        lam * 3, lam * 3, lam * 3, lam * 3])   # interação cabeça-olho
        prior_x, prior_y = np.zeros(N_FEATURES), np.zeros(N_FEATURES)
        prior_x[6:8] = 1.0
        prior_y[6:8] = 1.0
        prior_x[8], prior_y[8] = self.prior_dist
        return pen, prior_x, prior_y

    @staticmethod
    def _ridge(Phi, y, pen, prior):
        return np.linalg.solve(Phi.T @ Phi + np.diag(pen), Phi.T @ y + pen * prior)

    # ─── Ajuste com validação por alvo ───────────────────────────────────
    @staticmethod
    def _dobras(grupos, k=10):
        unicos = list(dict.fromkeys(grupos.tolist()))
        if len(unicos) <= k:
            return [np.isin(grupos, [g]) for g in unicos]
        return [np.isin(grupos, p) for p in np.array_split(np.array(unicos), k)]

    def _erro_cv(self, Px, Py, Y, dobras, lam):
        pen, wx0, wy0 = self._penalidades(lam)
        soma, n = 0.0, 0
        for teste in dobras:
            treino = ~teste
            wx = self._ridge(Px[treino], Y[treino, 0], pen, wx0)
            wy = self._ridge(Py[treino], Y[treino, 1], pen, wy0)
            pred = np.column_stack([Px[teste] @ wx, Py[teste] @ wy])
            soma += np.linalg.norm(pred - Y[teste], axis=1).sum()
            n += int(teste.sum())
        return soma / max(1, n)

    def ajustar(self):
        """Ajusta o modelo e devolve o erro estimado em alvos deixados de fora.

        Esse erro ajuda a detectar calibração ruim, mas não substitui um teste com pontos
        novos: se a cabeça andou junto com o alvo, ele pode sair otimista.
        """
        if len(set(self._grupos)) < 5:
            raise ValueError("A calibração precisa de pelo menos 5 alvos diferentes.")
        X = np.array(self._X, dtype=float)
        Y_px = np.array(self._Y, dtype=float)
        grupos = np.array(self._grupos)
        validas = np.isfinite(X).all(axis=1) & np.isfinite(Y_px).all(axis=1)
        X, Y_px, grupos = X[validas], Y_px[validas], grupos[validas]
        if len(set(grupos.tolist())) < 5:
            raise ValueError("Restaram menos de 5 alvos com amostras válidas.")
        Y = Y_px / self.W

        self._referencia(X, Y_px)
        Px, Py = self._features(X)
        dobras = self._dobras(grupos)
        erros = {lam: self._erro_cv(Px, Py, Y, dobras, lam) for lam in self.LAMBDAS}
        self.lam = min(erros, key=erros.get)

        pen, wx0, wy0 = self._penalidades(self.lam)
        self.wx = self._ridge(Px, Y[:, 0], pen, wx0)
        self.wy = self._ridge(Py, Y[:, 1], pen, wy0)
        self.calibrado = True
        self.relatorio = {
            "amostras": int(len(X)),
            "alvos": int(len(set(grupos.tolist()))),
            "erro_cv_px": float(erros[self.lam] * self.W),
            "lambda": float(self.lam),
        }
        return self.relatorio

    # ─── Uso ─────────────────────────────────────────────────────────────
    def prever(self, amostra):
        """Devolve (x_px, y_px), limitados à tela."""
        if not self.calibrado:
            raise RuntimeError("Chame ajustar() antes de prever().")
        Px, Py = self._features(np.array([_vetor(amostra)], dtype=float))
        x = float(Px[0] @ self.wx) * self.W
        y = float(Py[0] @ self.wy) * self.W
        return int(round(np.clip(x, 0, self.W))), int(round(np.clip(y, 0, self.H)))

    # ─── Dados para análise offline ──────────────────────────────────────
    def salvar_dados(self, caminho):
        """Salva amostras cruas e alvos para retestar modelos sem recalibrar pessoas."""
        with open(caminho, "w", encoding="utf-8") as f:
            json.dump({"campos": list(asdict(AmostraOlhar(0, 0, 0, 0, 0, 0, 0)).keys()),
                       "X": self._X, "Y": self._Y, "grupos": self._grupos,
                       "relatorio": self.relatorio}, f)
