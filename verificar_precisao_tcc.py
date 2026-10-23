import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# 1. Pasta onde os arquivos de dados do TCC são salvos
PASTA_SAIDA = "dados_precisao_tcc"

# 2. Busca automática pelo arquivo CSV mais recente gerado pelo seu main2.py
padrao_busca = os.path.join(PASTA_SAIDA, "catalogo_pontos_*.csv")
arquivos_csv = glob.glob(padrao_busca)

if not arquivos_csv:
    print(f"Nenhum arquivo CSV encontrado na pasta '{PASTA_SAIDA}'. Rode o seu main2.py primeiro!")
    exit()

# Seleciona o arquivo mais recente com base na data de modificação
caminho_csv = max(arquivos_csv, key=os.path.getmtime)
print(f"Carregando automaticamente o teste mais recente: {caminho_csv}")

# 3. Carrega os dados do CSV utilizando o Pandas
try:
    df = pd.read_csv(caminho_csv)
    print("Arquivo CSV carregado com sucesso!")
except Exception as e:
    print(f"Erro ao carregar o arquivo CSV: {e}")
    exit()

# 4. Cria a figura do gráfico de dispersão (estilo alvo de tiro)
plt.figure(figsize=(12, 10))

# 5. Loop para desenhar cada ponto do alvo e o ponto estimado pelo head tracking
for _, row in df.iterrows():
    p_id = int(row['Ponto_ID'])
    alvo_x, alvo_y = row['Alvo_X'], row['Alvo_Y']
    est_x, est_y = row['Estimado_X'], row['Estimado_Y']
    
    # Linha tracejada (vetor de erro) conectando o alvo real ao ponto estimado
    plt.plot([alvo_x, est_x], [alvo_y, est_y], color='gray', linestyle='--', alpha=0.6)
    
    # Desenha a Posição Real do Alvo (Cruz Azul)
    plt.scatter(alvo_x, alvo_y, color='blue', marker='X', s=130, zorder=3)
    
    # Desenha a Posição Estimada (Laranja se estourou o limite [0,0], Vermelho normal)
    cor_ponto = 'orange' if (est_x == 0 and est_y == 0) else 'red'
    plt.scatter(est_x, est_y, color=cor_ponto, marker='o', s=100, zorder=4)
    
    # Adiciona os rótulos de texto com os IDs dos pontos
    plt.text(alvo_x + 15, alvo_y, f"Alvo {p_id}", color='blue', fontsize=9, fontweight='bold')
    plt.text(est_x + 15, est_y, f"Est {p_id}", color='red', fontsize=9)

# 6. Configurações visuais e de eixos do gráfico
plt.title(f'Validação TCC - Teste Recente: {os.path.basename(caminho_csv)}', fontsize=13, fontweight='bold')
plt.xlabel('Coordenada X (pixels)', fontsize=12)
plt.ylabel('Coordenada Y (pixels)', fontsize=12)

# Inverte o eixo Y para corresponder ao sistema de coordenadas de tela (origem no canto superior esquerdo)
plt.gca().invert_yaxis()

# Limites dos eixos para abranger a tela inteira com folga
plt.xlim(-100, 2600)
plt.ylim(1800, -100)

plt.grid(True, linestyle=':', alpha=0.7)

# 7. Configuração da Legenda Personalizada
legend_elements = [
    Line2D([0], [0], marker='X', color='w', label='Posição Real do Alvo', markerfacecolor='blue', markersize=10),
    Line2D([0], [0], marker='o', color='w', label='Posição Estimada (Head Tracking)', markerfacecolor='red', markersize=10),
    Line2D([0], [0], marker='o', color='w', label='Ponto Saturado (Ex: [0,0])', markerfacecolor='orange', markersize=10),
    Line2D([0], [0], color='gray', linestyle='--', label='Vetor de Erro (Desvio)')
]
plt.legend(handles=legend_elements, loc='upper right', fontsize=10)

# 8. Ajuste de layout, salvamento automático da imagem e exibição interativa
plt.tight_layout()

# Salva o gráfico como imagem PNG na mesma pasta dos dados de precisão
nome_imagem_saida = os.path.join(PASTA_SAIDA, "imagem_verifica_precisao.png")
plt.savefig(nome_imagem_saida, dpi=300, bbox_inches='tight')
print(f"Gráfico salvo com sucesso em: {nome_imagem_saida}")

# Abre a janela interativa com o gráfico gerado
plt.show()