"""Test definitions inside the notebook without rerunning the experiments."""
import ast
from collections import Counter, deque
from functools import lru_cache
from pathlib import Path
import math

import nbformat
import networkx
import numpy as np
import pandas as pd
import pytest
from scipy import stats

PROJECT = Path(__file__).resolve().parents[1]
NOTEBOOK = nbformat.read(PROJECT / 'WordNet_Lab_Assignment.ipynb', as_version=4)
DEFINITIONS = {}
for cell in NOTEBOOK.cells:
    if cell.cell_type == 'code':
        for node in ast.parse(cell.source).body:
            if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in {
                'compute_min_max_depths','Similarities','squared_phrase_overlap','williams_test'}:
                DEFINITIONS[node.name] = node

for node in DEFINITIONS.values():
    exec(compile(ast.Module(body=[node],type_ignores=[]), '<notebook>', 'exec'), globals())

class Node(str):
    def name(self):
        return str(self)

def test_diamond_graph_and_scores():
    root, a, b, leaf, other = map(Node,['root','a','b','leaf','other'])
    graph = networkx.DiGraph([(leaf,a),(leaf,b),(a,root),(b,root)])
    graph.add_node(other)
    low, high = compute_min_max_depths(graph)
    model = Similarities(graph,high,Counter({leaf:2}))
    assert graph.in_degree(root) == 2
    assert graph.out_degree(root) == 0
    assert low[leaf] == high[leaf] == 2
    assert model.ancestors(leaf) == {leaf:0,a:1,b:1,root:2}
    assert model.ic[root] == pytest.approx(-math.log(6/7))
    assert model.score(a,b,'path') == pytest.approx(1/3)
    assert model.score(a,b,'wup') == pytest.approx(.5)
    assert model.score(a,b,'lch') == pytest.approx(math.log(2))
    assert model.score(a,b,'res') == pytest.approx(-math.log(6/7))
    assert model.score(a,b,'jcn') == pytest.approx(1/(2*math.log(1.5)))
    assert math.isinf(model.score(a,a,'jcn'))
    assert model.score(a,a,'path') == 1
    assert math.isnan(model.score(a,other,'path'))
    assert math.isnan(model.score(a,Node('absent'),'res'))

def test_phrase_overlap():
    assert squared_phrase_overlap({'water':[0], 'bird':[1]}, [('water','bird')]) == 4
    assert squared_phrase_overlap({'water':[0], 'bird':[2]}, [('water','bird')]) == 2

def test_williams():
    human = [0,1,2,3,4,5,6,7,8,9]
    x = [0,1,2,3,5,4,6,7,9,8]
    y = [5,4,1,0,2,6,7,3,9,8]
    t,p = williams_test(human,x,y)
    t_reversed,p_reversed = williams_test(human,y,x)
    assert t > 0 and 0 <= p <= 1
    assert t_reversed == pytest.approx(-t)
    assert p_reversed == pytest.approx(p)

def test_outputs():
    schemas = {
        'a':'part metric region value',
        'b':'measure dataset aggregation spearman ci_low ci_high coverage',
        'c':'system pos polysemy_band precision recall f1',
    }
    for part, schema in schemas.items():
        csv = pd.read_csv(PROJECT / 'results' / f'part_{part}_results.csv')
        assert list(csv.columns) == schema.split()
        assert len(csv)>0
    pairs = pd.read_csv(PROJECT / 'data/processed/hypernym_pairs.csv')
    assert len(pairs)>=5000
    assert pairs['type'].value_counts().nunique() == 1
    assert not pairs.duplicated(['word1','word2']).any()
    for column in ['disjoint_split','random_split']:
        per_type = pd.crosstab(pairs[column],pairs['type'])
        assert per_type.nunique(axis=1).eq(1).all()
    vocab = [set(frame.word1)|set(frame.word2) for _,frame in pairs.groupby('disjoint_split')]
    assert len(vocab) == 2 and vocab[0].isdisjoint(vocab[1])
    verification = pd.read_csv(PROJECT / 'results/similarity_verification.csv')
    assert verification.groupby('measure').size().eq(200).all()
    assert pd.read_csv(PROJECT / 'results/wsd_error_analysis.csv').shape[0] == 10
    assert set(pd.read_csv(PROJECT / 'results.csv').part) == set('ABCD')
    assert len(list((PROJECT / 'figures').glob('*.png'))) >= 18


def test_semcor_split_protocols():
    manifest = pd.read_csv(PROJECT / 'data/processed/semcor_file_splits.csv')
    required = manifest[manifest.protocol.eq('required')]
    supplemental = manifest[manifest.protocol.eq('supplemental')]
    assert not manifest.duplicated(['protocol','file_id']).any()
    assert set(required.file_id) == set(supplemental.file_id)
    ordered = sorted(required.file_id)
    assert sorted(required.loc[required.role.eq('test'),'file_id']) == ordered[int(.8*len(ordered)):]
    for _, subcorpus in supplemental.groupby(supplemental.file_id.str.split('/').str[0]):
        ordered = sorted(subcorpus.file_id)
        assert sorted(subcorpus.loc[subcorpus.role.eq('test'),'file_id']) == ordered[int(.8*len(ordered)):]
    official = pd.read_csv(PROJECT / 'results/part_c_results.csv')
    supplement = pd.read_csv(PROJECT / 'results/supplemental_wsd/part_c_results.csv')
    assert official.loc[official.pos.eq('n'),'f1'].isna().all()
    assert supplement.loc[supplement.pos.eq('n'),'f1'].notna().all()
    for location in (PROJECT / 'results', PROJECT / 'results/supplemental_wsd'):
        tuning = pd.read_csv(location / 'wsd_development_windows.csv')
        assert set(tuning.pos) == {'n','v'}
        assert tuning.groupby(['system','pos']).size().eq(4).all()
        assert tuning.accuracy.notna().all()
