"""Negative controls for compiler-event and graph equality; no saved local evidence."""
import copy
import json
import unittest

from debug_parity import PHASES, STAGES, check_linear_output, compare_events, compare_stages, parse_trace


def graph_report():
    # One shared input used twice: changing sharing must fail even if all node
    # labels and numeric results would stay the same.
    graph = {'root': 1, 'nodes': [
        {'id': 0, 'op': 'CONST', 'dtype': 'float', 'arg': '<float:0x1.0p+1>', 'src': []},
        {'id': 1, 'op': 'MUL', 'dtype': 'float', 'arg': 'None', 'src': [0, 0]},
    ]}
    return {'graphs': {phase: {stage: copy.deepcopy(graph) for stage in STAGES} for phase in PHASES}}


class TestDebugParity(unittest.TestCase):
    def test_linear_print_matches_returned_order(self):
        report = {'graphs': {phase: {'linearized': ['CONST', 'ADD', 'SINK']} for phase in PHASES}}
        raw = ''.join(f'LINEARIZE_BEGIN {phase}\n   0 Ops.CONST\n   1 Ops.ADD\n   2 Ops.SINK\nLINEARIZE_END {phase}\n'
                      for phase in PHASES)
        check_linear_output(raw, report)
        for changed in (raw.replace('1 Ops.ADD', '1 Ops.MUL'), raw.replace('1 Ops.ADD\n', ''),
                        raw.replace('0 Ops.CONST', '2 Ops.CONST'), raw.replace('1 Ops.ADD', '[lin] topo[1]\n1 Ops.ADD')):
            with self.assertRaises(AssertionError):
                check_linear_output(changed, report)

    def test_graph_equal(self):
        self.assertEqual(compare_stages(graph_report(), graph_report()), 9)

    def test_graph_mutations_fail(self):
        for field, value in (('op', 'ADD'), ('dtype', 'int'), ('arg', '<float:0x1.8p+1>')):
            with self.subTest(field=field):
                reference, changed = graph_report(), graph_report()
                changed['graphs']['update']['linear']['nodes'][0][field] = value
                with self.assertRaisesRegex(AssertionError, 'update/linear'):
                    compare_stages(reference, changed)

    def test_graph_sharing_fails(self):
        changed = graph_report()
        graph = changed['graphs']['forward']['scheduled']
        graph['nodes'].append(dict(graph['nodes'][0], id=2))
        graph['nodes'][1]['src'][1] = 2
        with self.assertRaisesRegex(AssertionError, 'sharing'):
            compare_stages(graph_report(), changed)

    def test_graph_missing_stage_fails(self):
        changed = graph_report()
        del changed['graphs']['backward']['rewritten']
        with self.assertRaisesRegex(AssertionError, 'stage set differs'):
            compare_stages(graph_report(), changed)

    def test_graph_extra_unreachable_node_fails(self):
        changed = graph_report()
        nodes = changed['graphs']['forward']['scheduled']['nodes']
        nodes.append(dict(nodes[0], id=2))
        with self.assertRaisesRegex(AssertionError, 'node count differs'):
            compare_stages(graph_report(), changed)

    def test_kernel_metadata_difference_fails(self):
        a, b = graph_report(), graph_report()
        a['graphs']['forward']['rewritten']['nodes'][1]['arg'] = {'beam': 0, 'estimates': [1, 8, 8]}
        b['graphs']['forward']['rewritten']['nodes'][1]['arg'] = {'beam': 0, 'estimates': [1, 4, 8]}
        with self.assertRaisesRegex(AssertionError, 'forward/rewritten'):
            compare_stages(a, b)

    def test_events_missing_duplicate_reordered_and_extra_fail(self):
        reference = {'events': {phase: ['graph', 'kernel'] for phase in PHASES}}
        for events in (['kernel'], ['graph', 'kernel', 'kernel'], ['kernel', 'graph'],
                       ['graph', 'graph:rewritten', 'kernel'], ['graph', 'pass-diagnostic', 'kernel'],
                       ['graph', 'linear-diagnostic', 'kernel']):
            with self.subTest(events=events):
                changed = copy.deepcopy(reference)
                changed['events']['forward'] = events
                with self.assertRaisesRegex(AssertionError, 'DEBUG=5 forward'):
                    compare_events(reference, changed, 5)

    def test_reference_cannot_silently_change_threshold(self):
        changed = {'events': {phase: ['kernel'] for phase in PHASES}}
        with self.assertRaisesRegex(AssertionError, 'Tinygrad DEBUG=5'):
            compare_events(changed, changed, 5)

    def test_parser_excludes_setup_but_preserves_duplicate_and_pass_events(self):
        rows = ['=== KERNEL setup ===']
        for phase in PHASES:
            rows.extend([f'DEBUG_PARITY_BEGIN {phase}', '=== GRAPH input ===',
                         '\x1b[32m=== KERNEL generated_name ===\x1b[0m',
                         '=== KERNEL duplicate ===', '[polygrad:codegen_stage] weak=0x123',
                         '[lin] topo[0] CONST',
                         f'DEBUG_PARITY_END {phase}'])
        rows.append('DEBUG_PARITY_RESULT ' + json.dumps({'graphs': {}, 'values': [], 'counters': {}}))
        report = parse_trace('\n'.join(rows), 'polygrad')
        self.assertEqual(report['events']['forward'], ['graph', 'kernel', 'kernel', 'pass-diagnostic', 'linear-diagnostic'])

    def test_tinygrad_uir_counts_completed_kernels(self):
        rows = []
        for phase in PHASES:
            rows.extend([f'DEBUG_PARITY_BEGIN {phase}', '%0 = param 1 slot=0 dtype=f32',
                         '%1 = sink %0 name=test', '%2 = sink %0 name=extra',
                         'void E(unsigned char* args) {', f'DEBUG_PARITY_END {phase}'])
        report = parse_trace('\n'.join(rows + ['DEBUG_PARITY_RESULT {}']), 'tinygrad')
        self.assertEqual(report['events']['forward'], ['graph', 'graph', 'kernel'])

    def test_truncated_trace_fails(self):
        with self.assertRaisesRegex(AssertionError, 'incomplete trace'):
            parse_trace('DEBUG_PARITY_BEGIN forward\n=== KERNEL k ===', 'polygrad')


if __name__ == '__main__':
    unittest.main()
