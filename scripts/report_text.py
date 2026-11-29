"""Prose and layout of the HTML report (Portuguese)."""
from __future__ import annotations

CSS = """
:root{color-scheme:light;--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#8a8984;--line:#e4e3df;
--card:#f4f3f0;--accent:#2a78d6;--accent-soft:#e8f0fb}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15.5px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,Helvetica,Arial,sans-serif}
main{max-width:900px;margin:0 auto;padding:40px 20px 80px}
h1{font-size:30px;line-height:1.2;margin:0 0 6px;letter-spacing:-.01em}
.lede{color:var(--ink2);margin:0 0 28px}
h2{font-size:21px;margin:44px 0 10px;padding-top:18px;border-top:1px solid var(--line)}
h3{font-size:16.5px;margin:26px 0 6px}
p,li{color:var(--ink)} .muted{color:var(--ink2)}
code,pre{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px}
pre{background:var(--card);padding:14px 16px;border-radius:8px;overflow-x:auto;line-height:1.5}
code{background:var(--card);padding:1px 5px;border-radius:4px}
pre code{background:none;padding:0}
figure{margin:18px 0}
figure img{width:100%;height:auto;border:1px solid var(--line);border-radius:8px;background:#fcfcfb}
figcaption{font-size:13px;color:var(--ink2);margin-top:6px}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:12px 0;display:block;overflow-x:auto}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--ink2);font-weight:600}
tr.hl td{background:var(--accent-soft);font-weight:600}
table.wrap th,table.wrap td{white-space:normal;min-width:84px}
.sub{color:var(--muted);font-weight:400;font-size:12px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:18px 0}
.tile{background:var(--card);border-radius:10px;padding:14px 16px}
.tile .v{font-size:28px;font-weight:650;letter-spacing:-.01em}
.tile .l{font-size:13px;color:var(--ink2)}
.callout{border-left:3px solid var(--accent);background:var(--accent-soft);padding:12px 16px;border-radius:0 8px 8px 0;margin:16px 0}
.warn{border-left-color:#eda100;background:#fdf5e3}
a{color:#1c5cab}
@media (max-width:600px){h1{font-size:24px}.tile .v{font-size:23px}}
"""


def render(f, n, tmain, ibm, ft, tft, bud, img):
    ibm_block = ""
    if ibm:
        e = ibm["estimation"]
        eff = ibm["effective_noise"]
        ibm_block = f"""
<p>As mesmas portas do protocolo (Bell, frame, CNOT bilateral, leitura Z) foram transpiladas para o
modelo de ruído do <b>IBM Heron (FakeTorino)</b>, com os dois “nós” emulados no mesmo chip (qubits físicos
{ibm['layout']}). A topologia heavy-hex não tem o ciclo de 4 qubits que o protocolo pede, então o transpilador
insere SWAPs: em média <b>{ibm['mean_2q_gates_per_circuit']:.0f} portas de 2 qubits</b> por circuito. As entradas
Bell-diagonais são realizadas por amostragem de Pauli (16 circuitos por frame, misturados com pesos
q<sub>e1</sub>q<sub>e2</sub>), {ibm['shots']:,} shots por circuito.</p>
<ul>
<li>Um modelo de ruído local <i>efetivo</i> com só 2 parâmetros (p<sub>2</sub> = {eff['p2_eff']:.4f},
p<sub>m</sub> = {eff['pm_eff']:.4f}), ajustado apenas em 3 estados de calibração, prevê a probabilidade de herald
nos 4 estados de teste com RMSE <b>{ibm['rmse_test_fitted']:.4f}</b>, contra <b>{ibm['rmse_test_ideal']:.4f}</b> do modelo
sem ruído local — erro {ibm['rmse_test_ideal'] / ibm['rmse_test_fitted']:.0f}× menor.</li>
<li>Ponta a ponta: a partir de {e['attempts_per_frame']:,} heralds por frame gerados no dispositivo simulado, o filtro do ACED
recupera o estado oculto q = {[round(x, 3) for x in e['q_hidden']]} com distância de traço
<b>{e['fitted_noise_model']['trace_distance']:.4f}</b> usando o modelo efetivo, contra
<b>{e['noiseless_model']['trace_distance']:.4f}</b> ignorando o ruído local (que também subestima F).</li>
</ul>
<p class="muted">Observação: p<sub>2</sub> efetivo ({eff['p2_eff']:.3f}) é ~6× o erro nominal de CZ do chip; provavelmente
absorve os SWAPs e a decoerência durante a leitura intermediária. Em hardware real o ACED deve ser calibrado assim:
poucos estados conhecidos → ruído efetivo → heralds viram medições confiáveis.</p>
{img(f['ibm'], 'heralds previstos vs medidos', narrow=True)}
<p class="muted" style="font-size:13px">Quadrados: estados de calibração; círculos: estados de teste (nunca usados no ajuste).</p>
"""
    budget_note = ""
    if bud:
        budget_note = f"""<p>Quanto mais pares brutos o link gera por “tempo de coerência do drift”, mais heralds o filtro
recebe: de 64 para 2048 pares por época, o ACED vai de {n['bud_aced_64']:.0f}% para {n['bud_aced_2048']:.0f}% do
oráculo (média de drift rápido e ciclo diurno) e a tomografia de {n['bud_tomo_64']:.0f}% para {n['bud_tomo_2048']:.0f}%.
O ACED fica à frente em todo o intervalo, e a vantagem é maior justamente quando a informação é escassa. Os métodos
que sacrificam pares continuam pagando os 10% de overhead e só observam o estado bruto, não o efeito das rodadas
mais profundas. O gap que sobra com muitos pares não é de informação, e sim do planejador (ver a seção anterior).</p>"""
    return f"""<!doctype html>
<html lang="pt-BR" data-theme="light"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ACED — relatório</title><style>{CSS}</style></head><body><main>
<h1>ACED — destilação de emaranhamento adaptativa em malha fechada</h1>
<p class="lede">Protótipo + benchmark · regimes NISQ e tolerante a falhas · 22 de setembro de 2026</p>
<div class="callout warn"><b>Versão 2.</b> Números regenerados depois da validação isolada, que encontrou e corrigiu uma
armadilha no planejador (quando nenhuma ação era segura, ele podia escolher entregar pares brutos e o filtro ficava sem
heralds). A correção melhorou o ACED no benchmark principal (e eliminou as violações com F* = 0,93),
mas piorou o ACED básico no teste com CNOT 2× pior que o calibrado. A comparação com a v1 está no relatório de
validação isolada.</div>

<div class="tiles">
<div class="tile"><div class="v">{n['aced_drift']:.0f}%</div><div class="l">do goodput do oráculo, média dos 4 cenários com drift (ACED)</div></div>
<div class="tile"><div class="v">{n['gain_vs_tomo']:+.0f}%</div><div class="l">goodput vs. tomografia periódica (10%) com o mesmo planejador</div></div>
<div class="tile"><div class="v">0</div><div class="l">pares sacrificados para estimação</div></div>
<div class="tile"><div class="v">1e-10</div><div class="l">concordância do modelo exato com a simulação de matriz densidade</div></div>
</div>

<h2>1. Resumo</h2>
<p>Protocolos de purificação por recorrência (BBPSSW, DEJMPS) rodam com um <b>frame fixo</b> — qual tipo de erro
(X, Y ou Z) fica <i>não detectado</i> na checagem de paridade — e uma <b>profundidade fixa</b>. Em links reais o ruído
é anisotrópico e <b>deriva</b> (ex.: rotação residual de polarização na fibra). Escolher o frame errado pode até
<i>piorar</i> o par (F 0,850 → 0,809 no exemplo abaixo), e escolher a profundidade sem saber F ou desperdiça pares
ou viola a fidelidade exigida pela aplicação.</p>
<p><b>Ideia central do ACED:</b> os bits de sucesso/falha (heralds) que toda rodada de destilação já produz — e que
hoje são descartados depois da pós-seleção — são medições do estado do link. O ACED os alimenta num filtro de
partículas bayesiano com taxa de drift auto-ajustável e, a cada época, escolhe frames + profundidade que maximizam os
pares entregues acima da fidelidade-alvo F*, com uma restrição de risco P(F ≥ F*) ≥ 1 − δ. A estimação sai
<b>de graça</b>: nenhum par é sacrificado.</p>
<div class="callout"><b>Resultados principais (regime NISQ, {n['n_seeds']} sementes × 5 cenários):</b>
<ul style="margin:6px 0 0">
<li>Com drift, o ACED entrega <b>{n['aced_drift']:.0f}%</b> do goodput do oráculo (que conhece o estado verdadeiro),
contra {n['tomo_drift']:.0f}% da tomografia periódica, {n['probe_drift']:.0f}% da “distimação” em malha aberta,
{n['dej3_drift']:.0f}% do DEJMPS R=3 fixo e {n['static_drift']:.0f}% de uma calibração perfeita feita só no início.</li>
<li>Violações de F* nos cenários com drift: {n['aced_viol']:.0f}% das épocas (ACED) vs {n['tomo_viol']:.0f}% (tomografia).
Sem a restrição de risco, o ACED cai para {n['neutral_drift']:.0f}% do oráculo com {n['neutral_viol']:.0f}% de
violações — o planejador consciente de risco é essencial.</li>
<li>Um DEJMPS R=2 fixo às vezes chega perto em goodput bruto ({n['dej2_drift']:.0f}% do oráculo com drift), mas viola F*
em {n['dej2_viol_min']:.0f}–{n['dej2_viol_max']:.0f}% das épocas conforme o cenário — é uma aposta no eixo do link. O R=3 fixo
quase nunca viola (≤ {n['dej3_viol_max']:.0f}%), mas entrega só {n['dej3_drift']:.0f}%. O ACED fica em ≤ {n['aced_viol_max']:.0f}% de violações em todos os cenários.</li>
<li><b>Robustez:</b> o ACED básico depende do ruído local calibrado — com CNOT 1,5× pior que o assumido cai para
{n.get('mis_aced_1.5_g', float('nan')):.0f}% do oráculo. A variante <b>autocalibrante</b>, que aprende p<sub>2</sub>/p<sub>m</sub>
junto com o link, mantém {n.get('mis_autocal_1.5_g', float('nan')):.0f}–{n.get('mis_autocal_0.5_g', float('nan')):.0f}% com
≤ {max(n.get('mis_autocal_1.5_v', 0), n.get('mis_autocal_2.0_v', 0)):.0f}% de violações e custa
~{n.get('aced_all', 0) - n.get('autocal_all', 0):.0f} pontos quando a calibração está certa.</li>
<li>Sem drift o ACED converge para {n['aced_static']:.0f}% do oráculo e supera em {n['aced_static_over_orcdej']:.0f}% até
um oráculo que conhece o estado mas está preso à sequência de frames do DEJMPS.</li>
<li>Tolerante a falhas: adaptar o frame economiza até uma rodada (2–2,3× menos pares brutos) nos alvos práticos
(1e-4…1e-12), mas o expoente assintótico de custo é o mesmo do DEJMPS; BBPSSW nem chega a 1e-4 em 12 rodadas.</li>
</ul></div>

<h2>2. O algoritmo</h2>
<h3>2.1 A primitiva: uma rodada de recorrência num frame</h3>
<p>Duas cópias de um par Bell-diagonal q = (q<sub>I</sub>, q<sub>X</sub>, q<sub>Z</sub>, q<sub>Y</sub>). Alice e Bob
aplicam um Clifford bilocal U ⊗ U* (que fixa |Φ⁺⟩ e permuta os tipos de erro), fazem CNOT bilateral, medem o par
alvo em Z e mantêm o par fonte se as paridades coincidem. Os erros que anticomutam com Z⊗Z são detectados;
o erro que cai no “slot Z” passa despercebido e <b>quase dobra</b>. Há 6 frames (S<sub>3</sub>); a escolha
relevante é qual erro fica sem detecção:</p>
<table><thead><tr><th>q = (0,85; X 0,02; Z 0,10; Y 0,03)</th><th>F após 1 rodada</th><th>P(sucesso)</th></tr></thead><tbody>
<tr><td>deixar X (menor erro) sem detecção</td><td><b>0,934</b></td><td>0,774</td></tr>
<tr><td>deixar Y sem detecção (DEJMPS)</td><td>0,917</td><td>0,789</td></tr>
<tr><td>deixar Z (maior erro) sem detecção</td><td>0,809 <span class="sub">pior que a entrada</span></td><td>0,905</td></tr>
</tbody></table>
<p>O modelo é exato para ruído de Pauli: a rodada é uma cadeia de Markov nos 16 rótulos (s<sub>1</sub>, s<sub>2</sub>)
dos dois pares, com despolarização de 1 qubit nas rotações (p<sub>1</sub>), de 2 qubits em cada CNOT
(p<sub>2</sub>), inversão de leitura (p<sub>m</sub>) e defasagem de memória (p<sub>mem</sub>). É vetorizado sobre
milhares de partículas × centenas de ações.</p>
<p class="muted">Achado lateral: sem erro de leitura, frames que deixam o mesmo erro sem detecção são equivalentes
(a rodada é simétrica nos slots X e Y), o que reduziria a busca de 6<sup>R</sup> para 3<sup>R</sup>. Um erro de leitura
quebra essa simetria — falsos aceites alimentam o slot X com I·X mas o slot Y com Z·X —, então o planejador busca
os 6 frames.</p>

<h3>2.2 Heralds como medições</h3>
<p>Sem ruído local, o frame que deixa e<sub>k</sub> sem detecção tem P(sucesso) = (F + e<sub>k</sub>)² + (1 − F − e<sub>k</sub>)²,
e os três frames juntos identificam q inteiro (o resultado do Disti-Mator). Rodadas mais profundas adicionam informação
porque dependem de q pelo mapa não linear. O ACED usa a verossimilhança binomial exata de <i>todas</i> as rodadas
do protocolo produtivo, incluindo o ruído local.</p>

<h3>2.3 O laço</h3>
<pre><code>estado: K = 1000 partículas θ_i (coordenadas log-razão de q, com F &gt; 1/2) e passo σ_i próprio
para cada época t:
  PREVER    log σ_i ← log σ_i + 0,05·ξ ;  θ_i ← θ_i + σ_i·ξ'      # taxa de drift auto-ajustável
            1% das partículas re-amostradas do prior               # captura saltos
  PLANEJAR  amostrar 128 partículas; para toda ação a = (f_1..f_R), R ≤ 3, f ∈ 6 frames (259 ações):
              F_i(a), Y_i(a) = fidelidade e rendimento pelo modelo exato com ruído local
            a* = argmax_a  E[Y(a)]   sujeito a  P(F(a) ≥ F*) ≥ 1 − δ      (δ = 0,1)
  EXECUTAR  rodar a* em todos os pares da época → contagens (n_r, s_r) por rodada
  ATUALIZAR w_i ← w_i · Π_r Binom(s_r | n_r, p_r(θ_i, a*)) ;  reamostrar se ESS &lt; K/2</code></pre>

<h3>2.4 O que é novo</h3>
<table class="wrap"><thead><tr><th>Trabalho</th><th>Estima o estado?</th><th>Adapta o protocolo?</th><th>Drift?</th><th>Custo de estimação</th></tr></thead><tbody>
<tr><td>BBPSSW / DEJMPS (1996)</td><td>não</td><td>não</td><td>não</td><td>—</td></tr>
<tr><td>Otimização offline (Krastanov 2019, Jansen 2022)</td><td>assume conhecido</td><td>sim, offline</td><td>não</td><td>—</td></tr>
<tr><td>Disti-Mator (2025)</td><td>sim, Bell-diagonal</td><td>não</td><td>não</td><td>pares dedicados</td></tr>
<tr><td>Adaptive Purification Controller (2026)</td><td>assume F conhecida</td><td>protocolo + profundidade</td><td>não</td><td>—</td></tr>
<tr class="hl"><td>ACED</td><td>sim, online</td><td>frame por rodada + profundidade, com restrição de risco</td><td>sim, taxa auto-ajustada</td><td>zero (heralds produtivos)</td></tr>
</tbody></table>
<p class="muted">Não consegui ler o artigo recente “Promise and Challenges of Distimation” (arXiv 2608.08745; o servidor
recusou o acesso). Ele é o trabalho mais próximo da parte de estimação e deve ser checado antes de qualquer
alegação de novidade pública.</p>

<h2>3. Validação física</h2>
<ul>
<li>O modelo de rótulos coincide com uma simulação independente de <b>matriz densidade de 4 qubits</b> (Qiskit: portas
H/S reais, CNOTs, canais de Kraus, leitura ruidosa, pós-seleção, traço parcial) com erro &lt; 1e-10, para os 6
frames e todos os tipos de ruído local; a saída permanece Bell-diagonal (coerências &lt; 1e-10).</li>
<li>A rotação R<sub>x</sub>(π/2) ⊗ R<sub>x</sub>(−π/2) do DEJMPS é exatamente o frame “Y sem detecção”; as fórmulas
fechadas de DEJMPS e BBPSSW são reproduzidas.</li>
<li>15 testes automáticos (<code>pytest tests/</code>).</li>
</ul>

<h2>4. Benchmark NISQ</h2>
<p><b>Link:</b> rotação residual de polarização (eixo e ângulo derivando) twirlada para Pauli + despolarização 4% +
defasagem 1,5% → F bruta entre 0,80 e 0,92 (mediana 0,87). <b>Nós:</b> p<sub>1</sub> = 10⁻³, p<sub>2</sub> = 10⁻² por CNOT,
p<sub>m</sub> = 10⁻² (ordem de grandeza IBM atual). <b>Meta:</b> F* = 0,95. <b>Orçamento:</b> 256 pares brutos por época,
400 épocas, {n['n_seeds']} sementes. <b>Cenários:</b> estático, drift lento, drift rápido, saltos aleatórios do eixo,
ciclo diurno. <b>Métrica:</b> goodput = pares entregues com F ≥ F* por par bruto (pares abaixo da meta contam zero).
Todos os métodos adaptativos usam o mesmo filtro e o mesmo planejador; só muda a fonte de dados.</p>
{img(f['mech'], 'mecanismo')}
<p class="muted" style="font-size:13px">O DEJMPS R=3 fixo é seguro, mas entrega pouco o tempo todo. O ACED acompanha o
oráculo na maior parte do tempo sem sacrificar pares; os picos do oráculo são janelas em que uma única rodada basta,
que o ACED não aproveita (ver “Onde o ACED ainda perde”).</p>
{img(f['main'], 'benchmark principal')}
<p class="muted" style="font-size:13px">Barras: média entre sementes da razão com o oráculo na mesma semente; traço = erro-padrão.</p>
<h3>Tabela completa — goodput · % de épocas violando F*</h3>
{tmain}
<h3>Ablações: de onde vem o ganho</h3>
<ul>
<li><b>Fonte de dados</b> (maior efeito): mesma decisão, dados diferentes → ACED {n['aced_drift']:.0f}% vs
tomografia {n['tomo_drift']:.0f}% vs sondas dedicadas {n['probe_drift']:.0f}% do oráculo. Os heralds são gratuitos
e medem justamente as combinações de q que importam para a ação escolhida.</li>
<li><b>Frame adaptativo vs só profundidade:</b> ACED completo {n['aced_drift']:.0f}% vs ACED restrito à sequência DEJMPS
{n['depthonly_drift']:.0f}%. O teto do “só profundidade” é o oráculo DEJMPS: {n['orcdej_drift']:.0f}%.</li>
<li><b>Restrição de risco:</b> sem ela ({n['neutral_drift']:.0f}%, {n['neutral_viol']:.0f}% de violações) o planejador
se torna otimista demais e cai num ciclo autoconfirmatório: protocolos rasos geram pouca informação sobre os erros
não detectados.</li>
</ul>
<h3>Onde o ACED ainda perde para o oráculo</h3>
<p>Nas séries da semente 0 dos cenários com drift, {n['gap_share_depth1_min']:.0f}–{n['gap_share_depth1_max']:.0f}% do gap
está nas janelas em que o link fica bom o bastante para <b>uma única rodada</b> atingir F* (rendimento ≈ 0,4 contra
≈ 0,18 com duas). Nessas janelas a fidelidade após uma rodada fica colada em 0,95, a restrição P(F ≥ F*) ≥ 0,9 não é
satisfeita e o ACED fica em duas rodadas — os picos do oráculo na figura acima. É um custo deliberado da garantia de
risco; dividir a época entre profundidades (hedging) ou buscar informação ativamente nessas janelas são as
melhorias mais promissoras.</p>
<h3>Informação por tempo de drift</h3>
{budget_note}
{img(f['budget'], 'orçamento')}
<h3>Meta de fidelidade</h3>
<p>Com F* = 0,93 o ACED chega a {n.get('tgt_aced_0.93', float('nan')):.0f}% do oráculo (tomografia:
{n.get('tgt_tomo_0.93', float('nan')):.0f}%) com {n.get('tgtv_aced_0.93', float('nan')):.0f}% de violações. Na primeira
versão essa meta dava 14% de violações: era a armadilha do planejador corrigida na validação isolada (quando nenhuma
ação era segura, ele podia entregar pares brutos e parar de receber heralds). Com F* = 0,97 o ACED chega a
{n.get('tgt_aced_0.97', float('nan')):.0f}% (tomografia: {n.get('tgt_tomo_0.97', float('nan')):.0f}%), enquanto um
oráculo preso aos frames do DEJMPS viola a meta em {n.get('tgtv_orcdej_0.97', float('nan')):.0f}% das épocas: com
R ≤ 3 e ruído NISQ, só a escolha de frame alcança 0,97 de forma confiável.</p>
{img(f['tgt'], 'meta', narrow=True)}
<h3>Robustez a erro de calibração do dispositivo</h3>
<p>O ACED interpreta os heralds através do modelo de ruído local. Quando o CNOT real é pior que o calibrado, o ACED
básico sofre mais que a tomografia, porque usa o modelo duas vezes (estimar e planejar): com erro real 1,5× o assumido,
cai para {n.get('mis_aced_1.5_g', float('nan')):.0f}% do oráculo com {n.get('mis_aced_1.5_v', float('nan')):.0f}% de
violações (tomografia: {n.get('mis_tomo_1.5_g', float('nan')):.0f}% / {n.get('mis_tomo_1.5_v', float('nan')):.0f}%).
Com 2× o quadro é parecido ({n.get('mis_aced_2.0_g', float('nan')):.0f}% /
{n.get('mis_aced_2.0_v', float('nan')):.0f}%): o ACED básico não deve ser usado sem uma calibração confiável do dispositivo.
Este experimento usa 4 sementes no cenário de saltos.</p>
<p><b>Correção: ACED autocalibrante.</b> Cada partícula carrega também fatores multiplicativos para p<sub>2</sub> e
p<sub>m</sub> do dispositivo (prior log-uniforme em [0,4×; 2,5×]). Heralds de profundidades e frames diferentes
dependem do ruído do link e do dispositivo de formas distintas, então o filtro aprende os dois; o que não é resolvido
é integrado pelo planejador, e a restrição de risco passa a cobrir a descalibração. Com erro real 1,5× e 2×:
{n.get('mis_autocal_1.5_g', float('nan')):.0f}% / {n.get('mis_autocal_1.5_v', float('nan')):.0f}% e
{n.get('mis_autocal_2.0_g', float('nan')):.0f}% / {n.get('mis_autocal_2.0_v', float('nan')):.0f}% (goodput / violações),
contra {n.get('mis_aced_2.0_g', float('nan')):.0f}% / {n.get('mis_aced_2.0_v', float('nan')):.0f}% do ACED básico em 2×.
A tomografia com o mesmo prior não melhora ({n.get('mis_tomoprior_2.0_g', float('nan')):.0f}% /
{n.get('mis_tomoprior_2.0_v', float('nan')):.0f}% em 2×): medir pares brutos não informa nada sobre o CNOT local.
Quando o dispositivo está bem calibrado, a variante autocalibrante custa pouco:
{n.get('autocal_all', float('nan')):.0f}% vs {n.get('aced_all', float('nan')):.0f}% do oráculo na média dos 5
cenários do benchmark principal.</p>
{img(f['mis'], 'robustez')}

<h2>5. NISQ em hardware: modelo de ruído IBM Heron</h2>
{ibm_block}

<h2>6. Regime tolerante a falhas</h2>
<p>Cada nó guarda qubits <b>lógicos</b> (surface code, distância d, p<sub>L</sub> = 0,1·(p/p<sub>th</sub>)<sup>(d+1)/2</sup>
com p = 10⁻³, p<sub>th</sub> = 10⁻²). Pares físicos do canal são teleportados para pares lógicos, herdando o ruído
anisotrópico do link; as operações locais têm erro ~p<sub>L</sub> (CNOT por lattice surgery = 2p<sub>L</sub>,
memória = 10p<sub>L</sub> por rodada). A rodada do ACED é só Clifford — CNOT bilateral, Cliffords de 1 qubit,
medida Z —, portanto transversal/lattice surgery, sem estados mágicos.</p>
{img(f['ft'], 'tolerante a falhas')}
<ul>
<li><b>Frames importam, twirl não:</b> BBPSSW converge só geometricamente e não atinge 1e-4 em 12 rodadas. DEJMPS e o
esquema adaptativo convergem super-exponencialmente: log(1/ε) cresce ≈1,5× por rodada, então o custo escala como
log(1/ε)<sup>κ</sup> com κ ≈ 1,7 para ambos.</li>
<li><b>O ganho da adaptação é um fator constante:</b> até uma rodada a menos (2–2,3× menos pares brutos) quando o eixo
do link está desalinhado com a convenção do DEJMPS (erro Y dominante) ou em alvos intermediários. O expoente
assintótico não muda.</li>
<li><b>A distância é ditada pelo piso p<sub>L</sub>:</b> o d mínimo é o mesmo para os dois esquemas; a adaptação reduz
rodadas e pares, não d. No regime tolerante a falhas o ruído local some da verossimilhança e o filtro do ACED só
precisa rastrear o link — a estimação fica mais fácil, não mais difícil.</li>
</ul>
{tft}
<p class="muted" style="font-size:13px">Qubits físicos por nó = (R + 1)·(2d² − 1), supondo recorrência depth-first com R + 1 slots de memória lógica.</p>

<h2>7. Limitações (honestas) e próximos passos</h2>
<ul>
<li><b>Twirl de Pauli:</b> resolvido na validação isolada. O modelo é exato para erros coerentes sem twirl
(heralds e fidelidade iguais até 1e-15), porque a rodada é covariante sob Paulis bilaterais.</li>
<li><b>Link sintético:</b> nesta rodada o drift é um modelo paramétrico. A validação isolada roda o ACED dentro do
SeQUeNCe 1.2 (geração heralded, latência, memórias com decoerência, pareamento assíncrono); ver o relatório de
validação.</li>
<li><b>Só recorrência 2→1:</b> a mesma ideia se estende a destilação n→k por códigos estabilizadores, onde o “frame”
vira a orientação do código diante do erro dominante.</li>
<li><b>Planejador míope:</b> decide por época, sem buscar informação ativamente; uma política de informação dirigida
pode fechar parte do gap restante para o oráculo.</li>
<li><b>Hardware real não executado:</b> o script já roda em IBM Quantum (token só por variável de ambiente), mas os
números aqui são do FakeTorino.</li>
<li>O artigo arXiv 2608.08745 não foi verificado (ver §2.4).</li>
</ul>

<h2>8. Reproduzir</h2>
<pre><code>pip install numpy scipy matplotlib qiskit qiskit-aer qiskit-ibm-runtime pytest
pytest tests/                                   # 15 testes (inclui matriz densidade)
python scripts/run_fake_ibm.py                  # IBM Heron (FakeTorino); real: IBM_BACKEND=... QISKIT_IBM_TOKEN=...
python scripts/run_benchmark.py all --seeds 8   # ~45 min em 2 núcleos
python scripts/run_ft_analysis.py
python scripts/make_report.py</code></pre>

<h2>9. Referências</h2>
<ul style="font-size:14px">
<li>Bennett et al., “Purification of noisy entanglement and faithful teleportation via noisy channels”, PRL 76, 722 (1996) — BBPSSW.</li>
<li>Deutsch et al., “Quantum privacy amplification and the security of quantum cryptography over noisy channels”, PRL 77, 2818 (1996) — DEJMPS.</li>
<li>Krastanov, Albert, Jiang, <a href="https://quantum-journal.org/papers/q-2019-02-18-123/">“Optimized entanglement purification”</a>, Quantum 3, 123 (2019).</li>
<li>Jansen et al., <a href="https://quantum-journal.org/papers/q-2022-05-19-715/">“Enumerating all bilocal Clifford distillation protocols through symmetry reduction”</a>, Quantum 6, 715 (2022).</li>
<li><a href="https://www.nature.com/articles/s42005-025-02352-2">“Disti-Mator, an entanglement distillation-based state estimator”</a>, Commun. Phys. (2025); <a href="https://arxiv.org/abs/2406.13937">arXiv:2406.13937</a>.</li>
<li><a href="https://arxiv.org/abs/2601.18351">“An Adaptive Purification Controller for Quantum Networks”</a>, arXiv:2601.18351 (2026).</li>
<li><a href="https://arxiv.org/abs/2608.08745">“Promise and Challenges of Distimation”</a>, arXiv:2608.08745 (2026) — não lido.</li>
</ul>
</main></body></html>"""
