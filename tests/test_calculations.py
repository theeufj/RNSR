"""Trusted source arithmetic must not certify an invented replacement value."""
import sqlite3

import pytest

from rnsr.db.artifact import CorpusDB
from rnsr.env.calculations import CalculationRegistry
from rnsr.env.sandbox import SandboxedRepl
from rnsr.ingest.model import Element, ParsedDocument, RawTable
from rnsr.ingest.pipeline import ingest


@pytest.fixture
def arithmetic_corpus(tmp_path):
    def parse(path):
        rows = [['Revenue', '100'], ['Costs', '250'], ['Interest', '10'],
                ['Small A', '0.1'], ['Small B', '0.2'], ['Zero', '0']]
        canonical = 'Item | Amount\n' + '\n'.join(' | '.join(r) for r in rows)
        return ParsedDocument(
            doc_id='report', source_path=str(path), sha256='b'*64, n_pages=1, parser='test',
            elements=[Element('heading', 'USD, fiscal 2022', 1, heading_level=1),
                      Element('table', canonical, 1)],
            tables=[RawTable(page=1, header=['Item', 'Amount'], rows=rows,
                             caption='Financial metrics', extractor='test')])
    out = tmp_path / 'corpus.db'
    ingest([tmp_path/'report.pdf'], out, parse=parse)
    return out


@pytest.fixture
def registry(arithmetic_corpus):
    with CorpusDB(arithmetic_corpus) as corpus:
        yield CalculationRegistry(corpus.conn)


def fact(registry, row):
    return registry.source_number('t_report_001', row, 'amount')


def test_source_is_resolved_from_original_cell_with_exact_span(registry):
    source = fact(registry, 1)
    assert source['value'] == '100.0'
    assert source['raw_value'] == '100'
    assert source['unit'] is None and source['period'] is None
    assert source['quote'] == 'Revenue | 100'
    span = source['source']
    text = registry.conn.execute('SELECT text FROM doc_text').fetchone()[0]
    assert text[span['char_start']:span['char_end']] == source['quote']
    assert span['column'] == 'amount' and span['rowid'] == 1
    assert len(span['source_span_id']) == 64


def test_metadata_is_retained_source_text_not_a_model_assertion(registry):
    text = registry.conn.execute('SELECT text FROM doc_text').fetchone()[0]
    unit_start, year_start = text.index('USD'), text.index('2022')
    source = registry.source_number(
        't_report_001', 1, 'amount',
        unit_span={'char_start': unit_start, 'char_end': unit_start+3},
        period_span={'char_start': year_start, 'char_end': year_start+4})
    assert source['unit'] == 'USD' and source['period'] == '2022'
    assert 'not semantically verified' in source['metadata_check']
    with pytest.raises(ValueError, match='requires char_start'):
        registry.source_number('t_report_001', 1, 'amount', unit_span={'value': 'EUR'})
    with pytest.raises(ValueError, match='outside retained'):
        registry.source_number('t_report_001', 1, 'amount', period_span={'char_start':9999,'char_end':10003})


def test_negative_arithmetic_and_full_derivation_survive_final(registry):
    revenue, costs, interest = [fact(registry, row) for row in (1, 2, 3)]
    earnings = registry.calculate('subtract', [revenue['id'], costs['id']])
    ratio = registry.calculate('divide', [earnings['id'], interest['id']])
    assert earnings['value'] == '-150.0'
    assert ratio['value'] == '-15'
    value, verification = registry.resolve_final(ratio['id'], '-15')
    assert value == '-15'
    assert verification['passed'] and verification['check'] == 'source_bound_calculation'
    assert len(verification['records']) == 5
    assert verification['claim_support'] == 'not_checked'
    assert {r['raw_value'] for r in verification['records'] if r['kind']=='source'} == {'100','250','10'}
    with pytest.raises(ValueError, match='differs'):
        registry.resolve_final(ratio['id'], '15')


def test_decimal_addition_has_no_new_float_rounding(registry):
    a, b = fact(registry, 4), fact(registry, 5)
    result = registry.calculate('sum', [a['id'], b['id']])
    assert result['value'] == '0.3'
    percent = registry.calculate('percent', [result['id']])
    assert percent['value'] == '30.0'
    assert percent['operation'] == 'percent'


@pytest.mark.parametrize('operand', ['100', 'calc_forged', {'value':'100'}, None])
def test_literals_and_forged_ids_cannot_enter_operations(registry, operand):
    a = fact(registry, 1)
    with pytest.raises(ValueError, match='unknown calculation/source id'):
        registry.calculate('divide', [a['id'], operand])


def test_caller_mutation_cannot_change_parent_records(registry):
    a = fact(registry, 1)
    a['value'] = '999'
    a['source']['column'] = 'forged'
    saved = registry.get(a['id'])
    assert saved['value'] == '100.0' and saved['source']['column'] == 'amount'
    result = registry.calculate('sum', [a['id']])
    result['value'] = '-999'
    with pytest.raises(ValueError, match='differs'):
        registry.resolve_final(result['id'], result['value'])


def test_ids_do_not_transfer_between_sessions(registry):
    other = CalculationRegistry(registry.conn)
    a = fact(registry, 1)
    with pytest.raises(ValueError, match='unknown calculation/source id'):
        other.get(a['id'])


def test_unsupported_math_zero_division_and_arity_fail(registry):
    a, zero = fact(registry, 1), fact(registry, 6)
    with pytest.raises(ValueError, match='division by zero'):
        registry.calculate('divide', [a['id'], zero['id']])
    with pytest.raises(ValueError, match='operation must'):
        registry.calculate('__import__("os")', [a['id']])
    with pytest.raises(ValueError, match='wrong number'):
        registry.calculate('divide', [a['id']])


@pytest.mark.parametrize('table,row,column', [
    ('documents',1,'n_pages'), ('t_report_001',True,'amount'),
    ('t_report_001',1,'item'), ('t_report_001',1,'amount__raw'),
    ('t_report_001',100,'amount'), ('t_report_001',1,'amount"; DROP TABLE documents;--'),
])
def test_only_registered_original_numeric_cells_are_operands(registry, table, row, column):
    with pytest.raises(ValueError):
        registry.source_number(table, row, column)


def test_annotation_numeric_column_is_not_a_source(registry, arithmetic_corpus):
    from rnsr.db import schema
    with sqlite3.connect(arithmetic_corpus) as conn:
        schema.add_annotation_column(conn, 't_report_001', 'invented')
    with pytest.raises(ValueError, match='original column'):
        registry.source_number('t_report_001', 1, 'invented')
    # Nor for counting: an annotation column is a model's label, not a row of the source.
    with pytest.raises(ValueError, match='original column'):
        registry.aggregate('count', [('t_report_001', 1, 'invented')])


def test_count_aggregate_accepts_any_original_column(registry, arithmetic_corpus):
    """A count is over rows: a text column identifies them. Seen live: a
    controller trying to count invoices through aggregate() was refused four
    ways and fell back to hand arithmetic."""
    rows = [('t_report_001', r, 'item') for r in (1, 2, 3)]
    agg = registry.aggregate('count', rows)
    assert agg['value'] == '3' and agg['n_rows'] == 3 and agg['columns'] == ['item']
    assert [r['value'] for r in agg['rows']] == ['Revenue', 'Costs', 'Interest']
    assert agg['min'] is None and agg['max'] is None
    assert registry.get(agg['id'])['value'] == '3'          # revalidates with the text digest
    parent = registry.aggregate('count', selection_sql="SELECT 't_report_001', rowid, 'item' FROM t_report_001 WHERE amount > 50")
    assert parent['value'] == '2' and parent['selection_executed_by'] == 'parent'
    value, report = registry.resolve_final(parent['id'], '2')
    assert value == '2' and report['passed'] is True
    for op in ('sum', 'mean', 'min', 'max'):
        with pytest.raises(ValueError, match='numeric'):
            registry.aggregate(op, rows)


def test_generation_changes_invalidate_existing_results(registry, arithmetic_corpus):
    from rnsr.db import schema

    a = fact(registry, 1)
    result = registry.calculate('sum', [a['id']])
    with sqlite3.connect(arithmetic_corpus) as conn:
        schema.unfreeze_corpus(conn)
        conn.execute("UPDATE documents SET ingested_at='replacement'")
        schema.finalize_corpus(conn)
    with pytest.raises(ValueError, match='source changed'):
        registry.resolve_final(result['id'], result['value'])


def test_same_generation_cell_replacement_cannot_reuse_result(registry, arithmetic_corpus):
    from rnsr.db import schema

    a = fact(registry, 1)
    result = registry.calculate('sum', [a['id']])
    with sqlite3.connect(arithmetic_corpus) as conn:
        schema.unfreeze_table(conn, 't_report_001')
        conn.execute('UPDATE t_report_001 SET amount=999 WHERE rowid=1')
    with pytest.raises(ValueError, match='value or evidence changed'):
        registry.resolve_final(result['id'], result['value'])


def test_source_id_cannot_be_presented_as_a_computation(registry):
    a = fact(registry, 1)
    with pytest.raises(ValueError, match='calculation or aggregate result id'):
        registry.resolve_final(a['id'], a['value'])


def test_limits_are_configurable_and_unlimited_by_default(registry, arithmetic_corpus):
    a = fact(registry, 1)
    # Research default: no operand cap. A 33-operand sum is one calculation.
    total = registry.calculate('sum', [a['id']] * 33)
    assert total['value'] == '3300.0'
    with CorpusDB(arithmetic_corpus) as corpus:
        bounded = CalculationRegistry(corpus.conn, max_operands=2, max_sources=1, max_records=2)
        x = bounded.source_number('t_report_001', 1, 'amount')
        with pytest.raises(ValueError, match='wrong number'):
            bounded.calculate('sum', [x['id']] * 3)
        with pytest.raises(ValueError, match='record limit'):
            bounded.source_number('t_report_001', 2, 'amount')
            bounded.source_number('t_report_001', 3, 'amount')


def test_aggregate_certificate_binds_rows_and_revalidates(registry, arithmetic_corpus):
    rows = [('t_report_001', r, 'amount') for r in (1, 2, 3)]
    agg = registry.aggregate('sum', rows, selection="SELECT rowid FROM t_report_001 WHERE rowid<=3")
    assert agg['kind'] == 'aggregate' and agg['value'] == '360.0' and agg['n_rows'] == 3
    assert agg['tables'] == ['t_report_001'] and agg['columns'] == ['amount']
    assert agg['min'] == '10.0' and agg['max'] == '250.0' and len(agg['rows_digest']) == 64
    assert [r['quote'] for r in agg['rows']] == ['Revenue | 100', 'Costs | 250', 'Interest | 10']
    assert registry.aggregate('count', rows)['value'] == '3'
    assert registry.aggregate('mean', rows)['value'] == '120.0'
    with pytest.raises(ValueError, match='repeated'):
        registry.aggregate('sum', rows + [rows[0]])
    with pytest.raises(ValueError, match='nonempty'):
        registry.aggregate('sum', [])
    with pytest.raises(ValueError, match='operation'):
        registry.aggregate('median', rows)
    # Aggregates compose with calculate and resolve through FINAL_CALC.
    credit = registry.aggregate('sum', [('t_report_001', 3, 'amount')])
    net = registry.calculate('subtract', [agg['id'], credit['id']])
    assert net['value'] == '350.0' and set(net['source_ids']) == {agg['id'], credit['id']}
    value, report = registry.resolve_final(net['id'], '350.0')
    assert value == '350.0' and report['check'] == 'source_bound_calculation'
    kinds = {r['kind'] for r in report['records']}
    assert kinds == {'calculation', 'aggregate'}
    assert 1 <= len(report['quotes']) <= 32 and all(q['matched'] for q in report['quotes'])
    # Source tables are immutable in the artifact (trigger), so tampering can
    # only reach the stored certificate; revalidation re-reads the rows and
    # detects a digest that no longer matches them.
    with sqlite3.connect(arithmetic_corpus) as rw, pytest.raises(sqlite3.IntegrityError, match='immutable'):
        rw.execute('UPDATE t_report_001 SET amount=999 WHERE rowid=2')
    registry._records[agg['id']]['rows_digest'] = '0' * 64
    with pytest.raises(ValueError, match='changed'):
        registry.get(agg['id'])


async def test_real_sandbox_aggregate_final_calc(arithmetic_corpus):
    async with SandboxedRepl() as sandbox:
        await sandbox.start(mode='docdb', corpus_db=str(arithmetic_corpus))
        cell = await sandbox.exec_cell("""
rows = [('t_report_001', r, 'amount') for (r,) in db.execute("SELECT rowid FROM t_report_001 WHERE rowid <= 3")]
agg = aggregate('sum', rows, selection='rowid <= 3')
FINAL_CALC(agg['id'])
""")
        assert cell.ok, cell.error
        assert cell.final['value'] == '360.0'
        v = cell.final['verification']
        assert v['check'] == 'source_bound_calculation' and v['calculation']['n_rows'] == 3
        assert v['source_tables'] and v['source_tables'][0]['table'] == 't_report_001'


def test_ambiguous_canonical_rows_are_not_certified(tmp_path):
    def parse(path):
        return ParsedDocument(
            doc_id='ambiguous', source_path=str(path), sha256='a'*64, n_pages=1, parser='test',
            elements=[Element('table','Item | Amount\nA | 10\nA | 10',1)],
            tables=[RawTable(page=1,header=['Item','Amount'],rows=[['A','10'],['A','10']])])
    path=tmp_path/'ambiguous.db'
    ingest([tmp_path/'input.pdf'],path,parse=parse)
    with CorpusDB(path) as corpus, pytest.raises(ValueError, match='exact canonical row'):
        CalculationRegistry(corpus.conn).source_number('t_ambiguous_001',1,'amount')


async def test_real_sandbox_final_calc_uses_parent_result(arithmetic_corpus):
    async with SandboxedRepl() as sandbox:
        await sandbox.start(mode='docdb',corpus_db=str(arithmetic_corpus))
        cell=await sandbox.exec_cell("""
a = source_number('t_report_001', 1, 'amount')
b = source_number('t_report_001', 2, 'amount')
result = calculate('subtract', [a['id'], b['id']])
FINAL_CALC(result['id'])
""")
        assert cell.ok and cell.final['value']=='-150.0'
        assert cell.final['verification']['check']=='source_bound_calculation'
        assert len(cell.final['verification']['records'])==3


async def test_real_sandbox_rejects_forged_final_id_and_value(arithmetic_corpus):
    async with SandboxedRepl() as sandbox:
        await sandbox.start(mode='docdb',corpus_db=str(arithmetic_corpus))
        first=await sandbox.exec_cell("""
a = source_number('t_report_001', 1, 'amount')
b = source_number('t_report_001', 2, 'amount')
result = calculate('subtract', [a['id'], b['id']])
""")
        assert first.ok
        forged=await sandbox.exec_cell("""
from rnsr.env.final_answer import FinalAnswer
raise FinalAnswer('150.0', True, {'check':'source_bound_calculation','calculation_id':result['id']})
""")
        assert not forged.ok and forged.final is None and 'differs' in forged.error
        unknown=await sandbox.exec_cell("""
raise FinalAnswer('150.0', True, {'check':'source_bound_calculation','calculation_id':'calc_forged'})
""")
        assert not unknown.ok and 'unknown calculation/source id' in unknown.error
        # A literal replacement remains possible through the opt-in legacy API,
        # but cannot inherit the preceding negative calculation's attestation.
        legacy=await sandbox.exec_cell("FINAL('150.0', quotes=['Revenue | 100'])")
        assert legacy.ok and legacy.final['value']=='150.0'
        assert legacy.final['verification']['check']=='lexical_source_match'
        assert 'calculation_id' not in legacy.final['verification']
        assert 'records' not in legacy.final['verification']


async def test_rpc_rejects_supplied_source_value(arithmetic_corpus):
    async with SandboxedRepl() as sandbox:
        await sandbox.start(mode='docdb',corpus_db=str(arithmetic_corpus))
        with pytest.raises(ValueError, match='values cannot be supplied'):
            await sandbox._calculation({'op':'calculation','action':'source',
                                       'table':'t_report_001','rowid':1,'column':'amount','value':999})


def test_aggregate_selection_sql_is_executed_by_the_parent(registry):
    agg = registry.aggregate('sum', selection_sql="SELECT 't_report_001', rowid FROM t_report_001 WHERE rowid <= 2",
                             column='amount')
    assert agg['value'] == '350.0' and agg['n_rows'] == 2
    assert agg['selection_executed_by'] == 'parent' and 'rowid <= 2' in agg['selection']
    three = registry.aggregate('count', selection_sql="SELECT 't_report_001' AS t, rowid, 'amount' FROM t_report_001")
    assert three['value'] == '6'
    with pytest.raises(ValueError, match='single SELECT'):
        registry.aggregate('sum', selection_sql="DELETE FROM t_report_001; SELECT 1", column='amount')
    with pytest.raises(ValueError, match='column='):
        registry.aggregate('sum', selection_sql="SELECT 't_report_001', rowid FROM t_report_001")
    with pytest.raises(ValueError, match='not both'):
        registry.aggregate('sum', [('t_report_001', 1, 'amount')], selection_sql="SELECT 1, 2, 'amount'")
    with pytest.raises(ValueError, match='nonempty'):
        registry.aggregate('sum', selection_sql="SELECT 't_report_001', rowid FROM t_report_001 WHERE rowid > 99",
                           column='amount')


async def test_real_sandbox_final_batch_with_certificates(arithmetic_corpus):
    async with SandboxedRepl() as sandbox:
        await sandbox.start(mode='docdb', corpus_db=str(arithmetic_corpus))
        cell = await sandbox.exec_cell("""
agg = aggregate('sum', selection_sql="SELECT 't_report_001', rowid FROM t_report_001 WHERE rowid <= 3", column='amount')
FINAL_BATCH({'q1': 'whatever the model typed', 'q2': 'Revenue'},
            quotes={'q2': ['Revenue | 100']}, calcs={'q1': agg['id']})
""")
        assert cell.ok, cell.error
        # The certified field's answer is the parent's value, not the model's text.
        assert cell.final['value'] == {'q1': '360.0', 'q2': 'Revenue'}
        v = cell.final['verification']
        assert v['q1']['check'] == 'source_bound_calculation' and v['q1']['calculation']['n_rows'] == 3
        assert v['q2']['check'] == 'lexical_source_match' and v['q2']['passed']
        forged = await sandbox.exec_cell("FINAL_BATCH({'q1': '1'}, calcs={'q1': 'agg_forged'})")
        assert not forged.ok and 'unknown calculation/source id' in forged.error


async def test_real_sandbox_final_batch_template_certificate(arithmetic_corpus):
    async with SandboxedRepl() as sandbox:
        await sandbox.start(mode='docdb', corpus_db=str(arithmetic_corpus))
        cell = await sandbox.exec_cell("""
agg = aggregate('mean', selection_sql="SELECT 't_report_001', rowid FROM t_report_001 WHERE rowid <= 3", column='amount')
FINAL_BATCH({'q1': 'x'}, calcs={'q1': {'id': agg['id'], 'template': 'Mean amount ${value}', 'decimals': 2}})
""")
        assert cell.ok, cell.error
        assert cell.final['value'] == {'q1': 'Mean amount $120.00'}
        assert cell.final['verification']['q1']['check'] == 'source_bound_calculations'
        bad = await sandbox.exec_cell("FINAL_BATCH({'q1': 'x'}, calcs={'q1': {'id': agg['id'], 'template': 'In FY2026 {value}'}})")
        assert not bad.ok and 'numeric answer literals' in bad.error


def test_aggregate_supports_mixed_table_rows_and_prose_text_spans(registry, arithmetic_corpus):
    text = registry.conn.execute("SELECT text FROM doc_text WHERE doc_id='report' ORDER BY page").fetchall()
    full = "".join(r[0] for r in text)
    needle = "100"
    pos = full.index(needle)
    # 1) selection_sql over cells WHERE row_kind='data' + controller text_spans
    mixed = registry.aggregate(
        'sum',
        selection_sql="SELECT DISTINCT table_name, row_idx, col_name FROM cells "
                      "WHERE col_name='amount' AND row_kind='data' AND row_idx <= 2",
        text_spans=[{'doc_id': 'report', 'char_start': pos, 'char_end': pos + len(needle)}],
    )
    assert mixed['value'] == '450.0'
    assert mixed['n_rows'] == 3 and mixed['n_text_spans'] == 1
    assert mixed['selection_executed_by'] == 'mixed'
    val, rep = registry.resolve_final(mixed['id'], mixed['value'])
    assert val == '450.0' and rep['passed']

    # 2) single 4-column parent-executed UNION ALL SQL mixing cells and text spans
    union_sql = (
        "SELECT 'cell', 't_report_001', rowid, 'amount' FROM t_report_001 WHERE rowid <= 2 "
        f"UNION ALL SELECT 'text', 'report', {pos}, {pos + len(needle)}"
    )
    parent_mixed = registry.aggregate('sum', selection_sql=union_sql)
    assert parent_mixed['value'] == '450.0' and parent_mixed['selection_executed_by'] == 'parent'


async def test_table_groups_clusters_tables_by_schema(arithmetic_corpus):
    async with SandboxedRepl() as sandbox:
        await sandbox.start(mode='docdb', corpus_db=str(arithmetic_corpus))
        cell = await sandbox.exec_cell("gs = table_groups()\nprint(len(gs), gs[0]['n_tables'])")
        assert cell.ok, cell.error
        assert cell.stdout.strip() == "1 1"


def test_final_calc_presents_bounded_precision(registry):
    from rnsr.env.calculations import present

    assert present('1.5671219971738106453132359868') == '1.5671'
    assert present('39.72836631742336') == '39.7284'
    assert present('360.0') == '360.0' and present('77976.25') == '77976.25' and present('-0.0153') == '-0.0153'
    a, b = fact(registry, 1), fact(registry, 2)
    ratio = registry.calculate('divide', [a['id'], b['id']])          # 100/250 = 0.4
    value, report = registry.resolve_final(ratio['id'], ratio['value'])
    assert value == '0.4' and report['answer'] == '0.4' and report['calculation']['value'] == ratio['value']
    third = registry.calculate('divide', [a['id'], registry.source_number('t_report_001', 3, 'amount')['id']])  # 100/10
    assert registry.resolve_final(third['id'], present(third['value']))[0] == third['value']


def test_scale_10_converts_units_without_arbitrary_literals(registry):
    from decimal import Decimal

    a = fact(registry, 1)  # 100
    millions = registry.scale_10(a['id'], -3)
    assert millions['operation'] == 'scale_10' and millions['power'] == -3 and millions['factor'] == '0.001'
    assert Decimal(millions['value']) == Decimal('0.1')
    thousands = registry.scale_10(millions['id'], 3)
    assert Decimal(thousands['value']) == Decimal('100')
    val, rep = registry.resolve_final(millions['id'], millions['value'])
    assert Decimal(val) == Decimal('0.1') and rep['passed']
    for bad_power in (0, True, False, 1.5, -13, 13, '3'):
        with pytest.raises(ValueError, match='scale_10 power'):
            registry.scale_10(a['id'], bad_power)


async def test_scale_10_and_source_ids_in_templates_work_in_sandbox(arithmetic_corpus):
    async with SandboxedRepl() as sandbox:
        await sandbox.start(mode='docdb', corpus_db=str(arithmetic_corpus))
        cell = await sandbox.exec_cell("""
a = source_number('t_report_001', 1, 'amount')
b = source_number('t_report_001', 2, 'amount')
scaled = scale_10(a['id'], -3)
FINAL(calcs={'scaled': scaled['id'], 'raw': a['id'], 'other': b['id']},
      template='Scaled is {scaled} million from {raw} thousand (vs {other} thousand).', decimals=2)
""")
        assert cell.ok, cell.error
        assert cell.final['value'] == 'Scaled is 0.10 million from 100.00 thousand (vs 250.00 thousand).'
        records = {r['id']: r for r in cell.final['verification']['records']}
        assert any(r.get('operation') == 'scale_10' and r.get('power') == -3 for r in records.values())

