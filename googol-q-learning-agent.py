import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt

GOOGOL = 10**100

# 1. Configurações do ambiente
estados = np.array(["inicio", 
                    "muito_menor", "menor", "pouco_menor",
                    "pouco_maior", "maior", "muito_maior"]) # Linha da nossa matriz q_table

acoes = np.array(["corte_10%", "corte_20%", "corte_25%", "corte_50%", "corte_75%", "corte_80%", "corte_90%"]) # Colunas do nosso q_table

dict_acoes = {"corte_10%" : 10, "corte_20%" : 20, "corte_25%" : 25, 
              "corte_50%" : 50, "corte_75%" : 75, "corte_80%" : 80, "corte_90%" : 90}

# q_Table, basicamente uma matriz de decisão que se baseia em dar pesos a partir de estados e ações
q_table = pd.DataFrame(np.zeros((len(estados), len(acoes))),columns=acoes, index=estados)

# Tabela de armazenamento de tentativas
metricas_colunas = ["Tentativa", "Rodada", "Estado_Atual", "Novo_Estado", "Chute", "Resposta", "Erro", 
                    "Erro_Anterior", "Recompensa_Rodada", "Recorde"]
metricas_lista = []

# 2. Parâmetros para o cérebro do robô
alpha = 0.1     # Taxa de aprendizado (o quanto ele absorve da nova informação)
gamma = 0.9     # Fator de desconto (foco na recompensa de longo prazo)
epsilon = 1   # Taxa de exploração (Começára 100% curioso e cairá até 0.05)

# tentativas = x, terá tentativas infinitas para acertar a cada tentativa
# A quantidade de vezes que ele vai tentar será até conseguir acertar em 100 tentativas

# 3. Loop para o treinamento
tentativa = 0
recorde = GOOGOL
# Ele vai aprender até conseguir acertar com menos de 20% dos números possiveis tentados
while tentativa <= 1000: 
    estado_atual = "inicio"
    MIN = 1
    MAX = GOOGOL

    resultado = random.randint(1,GOOGOL)
    erro_anterior = float('inf') # O primeiro passo sempre terá recompensa para o rôbo
    
    tentativa += 1
    rodada = 0
    
    epsilon = max(0.05, epsilon * 0.99)

    acertou = False

    while not acertou:
        rodada += 1

        # -- DECISION -- decide se vai experimentar ou seguir padrão a partir do ephilson
        if random.uniform(0,1) < epsilon:
            # Exploração
            acao_escolhida = np.random.choice(acoes)
        else:
            # Aproveitamento 
            acao_escolhida = q_table.loc[estado_atual].idxmax() # Retorna a coluna com maior número

        # -- ACTION -- ação do rôbo de chutar o número
        numero_escolhido = MIN + ((MAX - MIN) * dict_acoes[acao_escolhida]) // 100
        erro = (abs(numero_escolhido - resultado) * 100) // resultado

        if numero_escolhido > resultado:
            MAX = numero_escolhido - 1 # Define novos limites para o rôbo advinhar
                                       # -1 para impedir o loop infinito

            if erro >= 30.0:
                novo_estado = "muito_maior"
            elif erro >= 15.0:
                novo_estado = "maior"
            else:
                novo_estado = "pouco_maior"
        else:
            MIN = numero_escolhido + 1 # +1 para impedir o loop infinito

            if erro >= 30.0:
                novo_estado = "muito_menor"
            elif erro >= 15.0:
                novo_estado = "menor"
            else:
                novo_estado = "pouco_menor"

        # -- REWARD -- decide o quanto ele será recompensado
        recompensa = -1 # Sempre paga uma taxa por tentar chutar
        if numero_escolhido == resultado:
            recompensa = 100
            tentativas_ultima_vez = rodada
            recorde = rodada if recorde > rodada else recorde
            acertou = True
        elif erro_anterior > erro:
            recompensa += 5
        elif erro_anterior < erro:
            recompensa -= 5

        # -- LEARNING -- vai utilizar da equação de Bellman para calcular os pesos da q_Table
        q_atual = q_table.loc[estado_atual, acao_escolhida] # Pontuação da decisão atual

        max_q_futuro = q_table.loc[novo_estado].max() if not acertou else 0 # Pontuação Máxima do estado futuro

        # ATUALIZAÇÃO DA Q_TABLE COM EQUAÇÃO DE BELLMAN
        q_table.loc[estado_atual, acao_escolhida] = q_atual + alpha * (recompensa + gamma * max_q_futuro - q_atual)


        metricas_lista.append([tentativa, rodada, estado_atual, novo_estado,str(numero_escolhido),
                               str(resultado), erro, erro_anterior, recompensa, recorde])

        estado_atual = novo_estado
        erro_anterior = erro

print("Processo de aprendizado Finalizado")
print("Matriz de decisões q_table ::: \n", q_table)
print("Salvando em uma planilha para melhor vizualização...")

q_table.to_excel("results/Matriz_q_table.xlsx")

print("Salvando matriz de métricas e plotando gráficos de tentativas...")

# Salvando as métricas em um dataFrame
metricas = pd.DataFrame(metricas_lista, columns=metricas_colunas)

dados_grafico = metricas.groupby('Tentativa')['Rodada'].max()

plt.figure(figsize=(10, 5))
plt.plot(dados_grafico.index, dados_grafico.values, color='purple', alpha=0.7)
plt.title("Aprendizado de Máquina para adivinhar um Número entre 1 e GOOGOL")
plt.xlabel("Tentativa")
plt.ylabel("Rodadas")
plt.grid(True, linestyle='--', alpha=0.6)
        
plt.savefig("results/metricas_graficos.png")
plt.show()

metricas.to_excel("results/metricas.xlsx")