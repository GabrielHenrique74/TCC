import os
import sys
import glob
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Configurações de fechamento automático
EXIBIR_JANELA_GRAFICO = True   # Mude para False se quiser apenas salvar o PNG sem abrir janela
TEMPO_AUTO_FECHAR = 0.0        # Segundos que o gráfico fica aberto antes de fechar sozinho (0 = fechar manual)

# 1. Pasta raiz onde as subpastas de cada teste do TCC são salvas
PASTA_SAIDA = "dados_precisao_tcc"

# 2. Busca recursiva ("**") em todas as subpastas pelo arquivo CSV mais recente
padrao_busca = os.path.join(PASTA_SAIDA, "**", "catalogo_pontos_*.csv")
arquivos_csv = glob.glob(padrao_busca, recursive=True)

if not arquivos_csv:
    print(f"Nenhum arquivo CSV encontrado dentro de '{PASTA_SAIDA}'. Rode o script de captura primeiro!")
    sys.exit(0)

# Seleciona o arquivo mais recente com base na data de modificação
caminho_csv = max(arquivos_csv, key=os.path.getmtime)
pasta_teste_recente = os.path.dirname(caminho_csv)
nome_pasta_teste = os.path.basename(pasta_teste_recente)

print(f"Pasta do teste localizada: {pasta_teste_recente}")
print(f"Carregando automaticamente o CSV mais recente: {os.path.basename(caminho_csv)}")

# 3. Carrega os dados do CSV utilizando o Pandas
try:
    df = pd.read_csv(caminho_csv)
    print("Arquivo CSV carregado com sucesso!")
except Exception as e:
    print(f"Erro ao carregar o arquivo CSV: {e}")
    sys.exit(1)

# Descobre a resolução do monitor com base nos limites dos alvos do teste (com 15% de margem)
try:
    # Caso a largura e altura do monitor não venham de outro modo, calcula pelos alvos
    x_max = df['Alvo_X'].max()
    y_max = df['Alvo_Y'].max()
    
    # Detecção do tamanho aproximado do monitor (ex: 1920x1080) com base no maior alvo registrado
    largura_estimada = 1920 if x_max <= 1920 else int(x_max / 0.85)  # Compensando os 15% de margem
    altura_estimada = 1080 if y_max <= 1080 else int(y_max / 0.85)
except Exception:
    largura_estimada, altura_estimada = 1920, 1080  # Default caso falhe

# 4. Cria a figura do gráfico respeitando as proporções do monitor (Ex: 1920/1080 ≈ 1.77)
# Definimos a largura física e calculamos a altura exata para evitar qualquer distorção visual
largura_figura_polegadas = 13.0
altura_figura_polegadas = largura_figura_polegadas * (altura_estimada / largura_estimada)

fig, ax = plt.subplots(figsize=(largura_figura_polegadas, altura_figura_polegadas))

# Garante escala 1:1 absoluta (1 pixel em X tem a mesma distância visual que 1 pixel em Y)
ax.set_aspect('equal', adjustable='box')

# Conjunto para evitar desenhar o texto do mesmo Alvo 10 vezes sobrepostas
alvos_desenhados = set()

# 5. Loop para desenhar cada ponto do alvo e as amostras estimadas pelo head tracking
for _, row in df.iterrows():
    p_id = int(row['Ponto_ID'])
    alvo_x, alvo_y = row['Alvo_X'], row['Alvo_Y']
    est_x, est_y = row['Estimado_X'], row['Estimado_Y']
    
    # Linha tracejada (vetor de erro) conectando o alvo real ao ponto estimado
    ax.plot([alvo_x, est_x], [alvo_y, est_y], color='gray', linestyle='--', alpha=0.35, linewidth=0.8)
    
    # Desenha a Posição Real do Alvo e seu rótulo apenas uma vez por Ponto_ID
    if p_id not in alvos_desenhados:
        ax.scatter(alvo_x, alvo_y, color='blue', marker='X', s=120, zorder=5)
        # Offset para o rótulo não sobrepor ao alvo
        ax.text(alvo_x + 15, alvo_y - 15, f"Alvo {p_id}", color='blue', fontsize=8, fontweight='bold')
        alvos_desenhados.add(p_id)
    
    # Desenha a Posição Estimada (Laranja se estourou o limite [0,0], Vermelho normal)
    cor_ponto = 'orange' if (est_x <= 5 and est_y <= 5) else 'red'
    ax.scatter(est_x, est_y, color=cor_ponto, marker='o', s=60, alpha=0.6, zorder=4)
    
    # Adiciona o rótulo da estimativa (com ID da amostra)
    if 'Amostra_ID' in row:
        amostra_id = int(row['Amostra_ID'])
        if amostra_id == 10:  # Rótulo apenas para a última amostra do ponto, evitando poluição
            ax.text(est_x + 15, est_y + 15, f"Est {p_id}", color='red', fontsize=8)
    else:
        ax.text(est_x + 15, est_y + 15, f"Est {p_id}", color='red', fontsize=8)

# 6. Configurações visuais e de eixos do gráfico (Proporções exatas do monitor)
ax.set_title(f'Validação TCC - {nome_pasta_teste} ({os.path.basename(caminho_csv)})', fontsize=12, fontweight='bold', pad=12)
ax.set_xlabel('Coordenada X (pixels)', fontsize=10)
ax.set_ylabel('Coordenada Y (pixels)', fontsize=10)

# Inverte o eixo Y para corresponder ao sistema de coordenadas de tela (origem [0,0] no canto superior esquerdo)
ax.invert_yaxis()

# Define limites de visualização baseados no tamanho real do monitor (com uma leve margem de folga)
ax.set_xlim(-80, largura_estimada + 80)
ax.set_ylim(altura_estimada + 80, -80)

# Define intervalos de visualização das grades mais dinâmicos
ax.set_xticks(range(0, largura_estimada + 1, 200))
ax.set_yticks(range(0, altura_estimada + 1, 150))

ax.grid(True, linestyle=':', alpha=0.5)

# 7. Configuração da Legenda Personalizada
legend_elements = [
    Line2D([0], [0], marker='X', color='w', label='Posição Real do Alvo', markerfacecolor='blue', markersize=9),
    Line2D([0], [0], marker='o', color='w', label='Posição Estimada (Head Tracking)', markerfacecolor='red', markersize=8),
    Line2D([0], [0], marker='o', color='w', label='Ponto Saturado (Ex: [0,0])', markerfacecolor='orange', markersize=8),
    Line2D([0], [0], color='gray', linestyle='--', label='Vetor de Erro (Desvio)', linewidth=1)
]
ax.legend(handles=legend_elements, loc='upper right', fontsize=8.5, frameon=True, framealpha=0.9)

# 8. Ajuste de layout e salvamento automático da imagem na pasta do teste
plt.tight_layout()

nome_imagem_saida = os.path.join(pasta_teste_recente, "imagem_verifica_precisao.png")
plt.savefig(nome_imagem_saida, dpi=300, bbox_inches='tight')
print(f"Gráfico salvo com sucesso em: {nome_imagem_saida}")

# 9. Abre a visualização
if EXIBIR_JANELA_GRAFICO:
    if TEMPO_AUTO_FECHAR > 0:
        print(f"Exibindo gráfico por {TEMPO_AUTO_FECHAR} segundos...")
        plt.show(block=False)
        plt.pause(TEMPO_AUTO_FECHAR)
    else:
        plt.show()

plt.close('all')
print("Programa finalizado.")
sys.exit(0)


