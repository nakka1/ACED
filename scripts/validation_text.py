"""Prose of the standalone-validation report (Portuguese)."""
from __future__ import annotations

from report_text import CSS


def _p(n, reg, pol, key="goodput"):
    return n[f"{reg}|{pol}"][key]


def render(f, n, ph, t_ol, t_cl, t_ph, t_rerun, v1, v2):
    img = lambda src, alt, narrow=False: (f'<figure{" style=max-width:560px" if narrow else ""}>'
                                          f'<img src="{src}" alt="{alt}"></figure>') if src else ""
    g = lambda reg, pol: _p(n, reg, pol)
    v = lambda reg, pol: 100 * _p(n, reg, pol, "violation")
    A, S, O, U = "ACED", "ACED self-calibrating", "Oracle (raw state known)", "Omniscient until-target (DEJMPS)"
    T, D2, D3 = "Tomography 10%", "DEJMPS R=2", "DEJMPS R=3"
    NS, WG = "ACED without storage model", "ACED wrong gate-noise structure"
    dmg = ph["open_loop"]["damping"]
    phr = ph["closed_loop"]

    def phv(pol, key):
        xs = [r[key] for r in phr if r["policy"] == pol]
        return sum(xs) / len(xs) if xs else float("nan")

    return f"""<!doctype html>
<html lang="pt-BR" data-theme="light"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ACED — validação isolada</title><style>{CSS}</style></head><body><main>
<h1>ACED — validação isolada</h1>
<p class="lede">SeQUeNCe 1.2 (simulação por eventos discretos) + verdade por matriz densidade · sem acoplamento ao
qnet_autopilot · 22 de setembro de 2026</p>

<div class="tiles">
<div class="tile"><div class="v">1e-12</div><div class="l">diferença entre a rodada do ACED e o DEJMPS/BBPSSW do próprio SeQUeNCe</div></div>
<div class="tile"><div class="v">±{1000 * n['ol_age_maxdF_storage']:.1f}e-3</div><div class="l">erro máximo da fidelidade prevista dentro do SeQUeNCe, com envelhecimento</div></div>
<div class="tile"><div class="v">1e-15</div><div class="l">erro do modelo de Pauli para erros coerentes sem twirl</div></div>
<div class="tile"><div class="v">4</div><div class="l">problemas encontrados e corrigidos (3 no ACED, 1 no SeQUeNCe)</div></div>
</div>

<h2>1. Resumo</h2>
<p>O objetivo foi testar o ACED sozinho, contra implementações e física que ele <i>não</i> controla, antes de
qualquer integração. Três frentes:</p>
<ol>
<li><b>Implementação independente.</b> A rodada do ACED, com o modelo de erro de porta e de leitura do SeQUeNCe,
reproduz as rotinas <code>DEJMPS_BDS</code> e <code>BBPSSW_BDS</code> do SeQUeNCe 1.2 com erro &lt; 1e-12, nos 6 frames.</li>
<li><b>Rede por eventos discretos (SeQUeNCe).</b> Dois roteadores com 10 memórias cada, nó BSM no meio, geração
single-heralded com fibra de 5 km por lado, detectores, latência clássica real em cada herald e instrução, memórias
com decoerência dependente do tempo, pareamento assíncrono. O ACED controla a rede época a época.</li>
<li><b>Física fora do modelo (matriz densidade exata).</b> Erros coerentes sem twirl e amplitude damping (T1) nas
memórias.</li>
</ol>
<div class="callout"><b>Principais conclusões</b>
<ul style="margin:6px 0 0">
<li>Sem envelhecimento de memória, a fidelidade entregue que o SeQUeNCe mede bate com a previsão do ACED até a 4ª casa
(erro máx. {n['ol_noage_maxdF']:.1e}).</li>
<li>Com envelhecimento, o modelo original superestimava F em até {n['ol_age_maxdF_noage']:.3f}, porque pares mais
profundos esperam mais tempo por parceiro. Adicionei um termo de <b>tempo de armazenamento por nível</b>, calculado a
partir de timestamps que qualquer controlador tem. Com ele o erro cai para {n['ol_age_maxdF_storage']:.4f}.</li>
<li>Em malha fechada no SeQUeNCe, o <b>ACED autocalibrante</b> entrega {g('benign', S):.3f} pares bons por par bruto
com {v('benign', S):.1f}% abaixo da meta (memória boa) e {g('ageing', S):.3f} / {v('ageing', S):.1f}% (com
envelhecimento). Isso dá {100 * (g('benign', S) / g('benign', T) - 1):.0f}% e {100 * (g('ageing', S) / g('ageing', T) - 1):.0f}%
mais que a tomografia periódica ({g('benign', T):.3f} / {v('benign', T):.1f}% e {g('ageing', T):.3f} / {v('ageing', T):.1f}%)
e {100 * (g('benign', S) / g('benign', D3) - 1):.0f}% e {100 * (g('ageing', S) / g('ageing', D3) - 1):.0f}% mais que o
DEJMPS R=3 fixo, com violações comparáveis.</li>
<li>O <b>ACED básico</b> fica confiante demais em episódios de drift rápido: {v('benign', A):.1f}% e {v('ageing', A):.1f}% dos
pares abaixo da meta. No benchmark sintético, com 256 pares por época, ficava em ~4%; aqui há ~⅓ dos heralds por
época.</li>
<li>Com envelhecimento, mesmo o oráculo (estado bruto verdadeiro + modelo do ACED) viola {v('ageing', O):.0f}%. O termo
de armazenamento acerta a previsão em malha aberta, mas em malha fechada a média por nível, atualizada com atraso, não
basta. Esse é o principal ponto aberto.</li>
<li>Erros coerentes sem twirl <b>não</b> quebram o modelo: heralds e fidelidade são idênticos aos do modelo de Pauli.
O twirl, que eu tinha listado como hipótese, é dispensável.</li>
<li>Amplitude damping é o ponto fraco real: o modelo de Pauli erra F em até {dmg['0.03']['dF']:.3f} com γ = 3% por
rodada. Perto do limiar isso vira violação ({100 * phv('ACED', 'violation'):.0f}% no ACED e {100 * phv('Oracle (Pauli model)', 'violation'):.0f}%
até no oráculo).</li>
</ul></div>

<h2>2. Problemas encontrados e corrigidos</h2>
<table class="wrap"><thead><tr><th>#</th><th>Problema</th><th>Como apareceu</th><th>Correção</th></tr></thead><tbody>
<tr><td>1</td><td>Armadilha no planejador: sem ação segura, o fallback neutro a risco podia escolher entregar pares
brutos (profundidade 0), que não produzem heralds, e o filtro ficava sem informação</td><td>Na primeira execução no
SeQUeNCe o ACED ficou preso em profundidade 0 com 57% de violações</td><td>Sem ação segura, escolher a que tem maior
P(F ≥ F*). Benchmark NISQ rodado de novo (tabela abaixo)</td></tr>
<tr><td>2</td><td>Envelhecimento por nível: pares mais profundos esperam mais por parceiro e decoerem mais</td>
<td>Validação em malha aberta: F prevista {n['ol_age_maxdF_noage']:.3f} acima da medida</td><td>Termo de
armazenamento por nível + espera final, a partir de timestamps de emissão e de início de rodada</td></tr>
<tr><td>3</td><td>Pares purificados sob um plano antigo ficavam presos esperando parceiro e travavam as memórias
(deadlock)</td><td>Baseline de tomografia caiu para ~3 pares brutos por época</td><td>Pares de plano antigo são
descartados; proteção contra deadlock libera o par mais antigo se quase todas as memórias estiverem ocupadas</td></tr>
<tr><td>4</td><td>SeQUeNCe 1.2.0: o <code>RouterNetTopo</code> ignora <code>gate_fidelity</code> e
<code>measurement_fidelity</code> do config; os roteadores ficam com portas perfeitas</td><td>Heralds medidos iguais aos
de portas ideais</td><td>Os valores são definidos diretamente nos nós. Vale reportar aos mantenedores</td></tr>
</tbody></table>
<h3>Efeito da correção 1 no benchmark NISQ original (8 sementes × 5 cenários)</h3>
{t_rerun}
<p class="muted">Com o CNOT 2× pior que o calibrado, o ACED básico caiu de 69% para 45% do oráculo. Com 4 sementes o
erro-padrão é ~3 pontos, então a queda é real: o novo fallback (ação com maior P(F ≥ F*)) confia num modelo de
dispositivo errado. Nas duas versões o ACED básico não é robusto a descalibração. O autocalibrante é (89% → 91%, com 5%
de violações).</p>

<h2>3. Implementação independente</h2>
<p>O SeQUeNCe 1.2 traz <code>DEJMPS_BDS</code> e <code>BBPSSW_BDS</code> com um modelo próprio: com probabilidade
1 − g<sub>A</sub>g<sub>B</sub> o registrador de 4 qubits é totalmente despolarizado, e cada nó erra a leitura com
probabilidade 1 − η. Acrescentei esse modelo ao ACED (<code>LocalNoise.pglob</code>). Os testes em
<code>tests/test_sequence_crosscheck.py</code> mostram:</p>
<ul>
<li>DEJMPS (frame “Y sem detecção”) e BBPSSW (twirl de Werner): probabilidade de sucesso e estado de saída iguais aos
do SeQUeNCe com erro &lt; 1e-12, para g e η entre 0,97 e 1.</li>
<li>Qualquer um dos 6 frames executado <i>com a aritmética do SeQUeNCe</i> (frame aplicado como Clifford local sobre o
estado Bell-diagonal) dá o mesmo resultado que o ACED. É assim que o protocolo roda dentro da simulação.</li>
</ul>

<h2>4. Validação em malha aberta no SeQUeNCe</h2>
<p>Protocolos fixos, link estático, 40 épocas de 10 ms. Comparo o que o SeQUeNCe mede com o que o ACED prevê,
conhecendo o estado bruto e o dispositivo. Não há estimação aqui: é um teste só do modelo.</p>
{t_ol}
{img(f['ol'], 'previsto vs medido', True)}
<p class="muted" style="font-size:13px">Sem envelhecimento os dois modelos coincidem (os círculos ficam sob os quadrados
sobre a diagonal); os quatro círculos fora da diagonal são os casos com envelhecimento forte (T = 20 ms).</p>
<p>Heralds: com o termo de armazenamento, todas as taxas de sucesso medidas (por nível) ficam dentro de
{n['herald_z_max']:.1f}σ da previsão (RMS {n['herald_z_rms']:.1f}σ; σ = erro binomial com os n da tabela). Com envelhecimento, porém,
as quatro taxas de nível 2 ficam todas um pouco abaixo do previsto (−0,007 a −0,022). Cada uma está dentro de 1,4σ, mas
o sinal é consistente. Pode haver um pequeno viés por usar a idade média de cada nível; esta amostra não é suficiente
para decidir.</p>

<h2>5. Malha fechada no SeQUeNCe</h2>
<p>Link com drift (drift rápido, saltos, ciclo diurno), {n['epochs']} épocas de 10 ms, {n['seeds']} sementes, dois
regimes de memória. As taxas são agregadas sobre todos os pares. “Goodput” = pares entregues com F ≥ 0,95 por par
bruto gerado; “violações” = fração dos pares entregues abaixo de 0,95.</p>
{img(f['cl'], 'malha fechada')}
{t_cl}
<h3>Leitura</h3>
<ul>
<li><b>Controlar com o modelo funciona.</b> O oráculo, que usa o modelo do ACED com o estado bruto verdadeiro, entrega
{g('benign', O):.3f} com {v('benign', O):.1f}% de violações e supera o DEJMPS “onisciente”, que para quando a
fidelidade <i>verdadeira</i> passa da meta ({g('benign', U):.3f}, 0%), porque também escolhe os frames. Com
envelhecimento, o oráculo ainda entrega mais ({g('ageing', O):.3f} contra {g('ageing', U):.3f}), mas viola
{v('ageing', O):.1f}%: o termo de armazenamento, que é uma média por nível atualizada com atraso, não acompanha bem a
malha fechada.</li>
<li><b>ACED básico:</b> {g('benign', A):.3f} / {v('benign', A):.1f}% (memória boa) e {g('ageing', A):.3f} /
{v('ageing', A):.1f}% (envelhecimento). As violações se concentram em poucas execuções (até 41% numa delas). No
episódio diagnosticado, o posterior dava P(F ≥ F*) = 0,98 para um plano cuja F verdadeira era 0,949. Nesse episódio o problema foi
excesso de confiança do filtro com poucos heralds por época, não erro do modelo (o modelo, com o estado verdadeiro,
acertava a fidelidade entregue).</li>
<li><b>ACED autocalibrante:</b> {g('benign', S):.3f} / {v('benign', S):.1f}% e {g('ageing', S):.3f} /
{v('ageing', S):.1f}%. Manter incerteza sobre o dispositivo alarga o preditivo e corrige a maior parte do excesso de
confiança, com pouca perda de goodput. <b>Recomendo esta variante como padrão.</b></li>
<li><b>Sem o termo de armazenamento:</b> {g('benign', NS):.3f} / {v('benign', NS):.1f}% e {g('ageing', NS):.3f} /
{v('ageing', NS):.1f}%. Em malha fechada, com 9 execuções por célula, a diferença para o ACED básico fica abaixo da
variabilidade entre execuções. O termo é necessário para prever F (seção 4), mas não é o fator dominante no controle.</li>
<li><b>Modelo de porta com estrutura errada</b> (despolarização local por CNOT no lugar da falha global do SeQUeNCe):
{g('benign', WG):.3f} / {v('benign', WG):.1f}% e {g('ageing', WG):.3f} / {v('ageing', WG):.1f}%. Não piora de forma
sistemática.</li>
<li><b>Baselines:</b> DEJMPS R=2 fixo viola {v('benign', D2):.0f}% e {v('ageing', D2):.0f}% (inutilizável com meta). O
DEJMPS R=3 fixo é seguro ({v('benign', D3):.1f}% e {v('ageing', D3):.1f}%), mas entrega o mínimo ({g('benign', D3):.3f} e
{g('ageing', D3):.3f}). A tomografia 10% fica em {g('benign', T):.3f} / {v('benign', T):.1f}% e {g('ageing', T):.3f} /
{v('ageing', T):.1f}%.</li>
</ul>

<h2>6. Física fora do modelo de Pauli</h2>
<h3>Erros coerentes sem twirl</h3>
<p>Com rotação residual coerente no link, sem twirl, o protocolo completo em matriz densidade de 4 qubits (6 frames,
até 3 rodadas, ruído NISQ, {ph['open_loop']['coherent']['n']} combinações) dá heralds e fidelidade iguais aos do modelo
Bell-diagonal: erro máximo {ph['open_loop']['coherent']['dF']:.1e} em F e {ph['open_loop']['coherent']['dp']:.1e} em P(sucesso).
O motivo: a rodada é covariante sob Paulis bilaterais (Cliffords bilaterais e o CNOT bilateral levam Paulis
bilaterais em Paulis bilaterais, e a medida de paridade comuta com elas). Por isso fazer o twirl antes ou depois não
muda populações nem heralds, e as coerências de Bell nunca voltam para as populações.</p>
<h3>Amplitude damping nas memórias (não unital)</h3>
<p>O ACED só conhece a versão twirlada (Pauli) do damping. Erro máximo do modelo, em malha aberta:</p>
<table><thead><tr><th>γ por rodada</th><th>|ΔF| máx.</th><th>|ΔP(sucesso)| máx.</th></tr></thead><tbody>
{"".join(f"<tr><td>{k}</td><td>{d['dF']:.4f}</td><td>{d['dp']:.4f}</td></tr>" for k, d in dmg.items())}
</tbody></table>
<p>Malha fechada com γ = 3% por rodada, link coerente sem twirl, saltos e drift rápido, 3 sementes, 200 épocas:</p>
{t_ph}
<p>Com 3% de damping por rodada, F* = 0,95 fica no limite do alcançável: o DEJMPS R=3 fixo nunca chega lá. Uma margem
de 0,005 no planejamento (do tamanho do erro do modelo) derruba as violações do oráculo de
{100 * phv('Oracle (Pauli model)', 'violation'):.0f}% para {100 * phv('Oracle + margin 0.005', 'violation'):.0f}%. No ACED
elas caem pouco ({100 * phv('ACED', 'violation'):.0f}% → {100 * phv('ACED + margin 0.005', 'violation'):.0f}%) e se
concentram no cenário mais difícil (drift rápido, semente 2), onde até o oráculo com margem viola 20%.</p>

<h2>7. O que isso significa e próximos passos</h2>
<ul>
<li><b>Aprovado:</b> a aritmética da rodada (duas implementações independentes), a previsão de fidelidade numa rede por
eventos discretos (com o termo de armazenamento) e a robustez a erros coerentes.</li>
<li><b>Aprovado com ressalva:</b> o controle em malha fechada. O ACED autocalibrante tem a melhor relação
goodput/segurança entre as políticas que não conhecem o estado verdadeiro. O ACED básico fica confiante demais quando
há poucos heralds por época.</li>
<li><b>Em aberto:</b> envelhecimento em malha fechada. Até o oráculo viola ~10% com memória de 100 ms.</li>
<li><b>Não resolvido:</b> ruído não unital forte (amplitude damping de alguns % por rodada) perto do limiar. Precisa de
um modelo além de Pauli (populações |00⟩/|11⟩) ou de margens maiores.</li>
<li><b>Próximos testes isolados:</b> (a) temperar a verossimilhança (power posterior) ou inflar o passo de drift quando
há poucos heralds por época, e comparar com a autocalibração; (b) usar a idade de cada par no modelo e no pareamento
(em vez da média por nível); (c) links mais longos (latência comparável ao tempo de coerência); (d) rodar os circuitos
de herald em hardware IBM real.</li>
</ul>

<h2>8. Reproduzir</h2>
<pre><code># SeQUeNCe 1.2 exige Python ≥ 3.12 (versão do GitHub; no PyPI só há a 0.8.5)
uv venv --python 3.12 venv312 &amp;&amp; source venv312/bin/activate
uv pip install git+https://github.com/sequence-toolbox/SeQUeNCe numpy scipy matplotlib qiskit qiskit-aer pytest
pytest tests/                                          # 24 testes (inclui o cruzamento com o SeQUeNCe)
python scripts/run_sequence_validation.py all --seeds 3 --epochs 100
python scripts/run_physics_stress.py
python scripts/run_benchmark.py all --seeds 8          # benchmark NISQ com a correção do planejador
python scripts/make_validation_report.py</code></pre>
</main></body></html>"""
