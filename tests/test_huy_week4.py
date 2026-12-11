"""Offline protocol tests and real tiny-SAM integration; no MRI metric claims."""
import argparse
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from segment_anything.modeling import (ImageEncoderViT, MaskDecoder, PromptEncoder,
                                      Sam, TwoWayTransformer)

from data.medsam_huy_week4 import HuyMedSAMDataset, collate_segmentation, load_split, padded_boxes
from engine.train_medsam_lora_huy import (best_payload, evaluate_rows, load_run_checkpoint,
                                         mask_from_logits, select_padding, summarize,
                                         sync_outputs, train)
from models.medsam_lora import MedSamLoRA
from models.medsam_lora_huy import decode_embeddings, enable_gradient_checkpointing


def tiny_sam():
    return MedSamLoRA(Sam(
        image_encoder=ImageEncoderViT(img_size=32, patch_size=8, embed_dim=32,
                                     depth=2, num_heads=4, out_chans=32, use_rel_pos=True,
                                     window_size=2, global_attn_indexes=(1,)),
        prompt_encoder=PromptEncoder(embed_dim=32, image_embedding_size=(4, 4),
                                     input_image_size=(32, 32), mask_in_chans=8),
        mask_decoder=MaskDecoder(transformer_dim=32,
            transformer=TwoWayTransformer(depth=2, embedding_dim=32, num_heads=4, mlp_dim=64),
            num_multimask_outputs=3, iou_head_depth=3, iou_head_hidden_dim=32)))


def tiny_batches():
    generator = torch.Generator().manual_seed(10)
    batches = []
    for i in range(3):
        target = torch.zeros(1, 32, 32)
        target[:, 8:22, 10:24] = 1
        batches.append(collate_segmentation([{'image': torch.rand(3, 32, 32, generator=generator),
            'mask': target, 'box': torch.tensor([10., 8., 24., 22.]),
            'original_mask': target[0].numpy().astype(np.uint8), 'sample_id': str(i), 'label': i+1}]))
    return batches


def arguments(out):
    return argparse.Namespace(out=Path(out), root=Path(out), device='cpu', amp=False,
        seed=42, epochs=2, patience=5, min_delta=0.0001, lr_lora=.001, lr_decoder=.001,
        weight_decay=.01, accumulation=2, jitter=1., loss='focal', resume='auto', sync_dir=None)


class TestWeek4Geometry(unittest.TestCase):
    def test_manifest_json_roundtrip_and_existing_prompt_cache(self):
        from engine.train_medsam_lora_huy import read_prompts
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            prepared = root/'prepared'; prepared.mkdir()
            mask = np.full((2, 2), 255, np.uint8)
            cv2.imwrite(str(root/'mask.png'), mask)
            records = []
            for i in range(2192):
                image = np.array([[i % 256, i // 256], [50, 100]], dtype=np.uint8)
                name = f'{i}.png'
                cv2.imwrite(str(root/name), image)
                records.append({'sample_id': str(i), 'duplicate_group': str(i), 'has_mask': True,
                                'has_tumor': 1, 'sub_class_label': i % 3 + 1,
                                'img_path': name, 'mask_path': 'mask.png'})
            split = {'train': list(range(1534)), 'val': list(range(1534, 1863)),
                     'test': list(range(1863, 2192))}
            (prepared/'ds2_annotations.json').write_text(json.dumps(records))
            (prepared/'splits.json').write_text(json.dumps({'ds2': [split]}))
            partitions, manifest = load_split(root, prepared)
            # Reproduce the real export -> JSON file -> train/evaluate transition.
            self.assertEqual(manifest, json.loads(json.dumps(manifest)))
            rows = [{'split': part, 'sample_id': r['sample_id'], 'box_1024': [1., 1., 512., 512.],
                     'p_tumor': .9, 'detected': True}
                    for part in ('val', 'test') for r in partitions[part]]
            payload = {'format_version': 1, 'manifest': manifest, 'threshold': .4,
                       'box_padding_applied': 0., 'rows': rows}
            path = root/'raw_vit_prompts.json'
            path.write_text(json.dumps(payload))
            prompts, _ = read_prompts(argparse.Namespace(out=root), partitions, manifest)
            self.assertEqual(len(prompts), 658)
            self.assertEqual({'dataset': manifest}, json.loads(json.dumps({'dataset': manifest})))
            for field, changed in (('split_sha256', 'different split'),
                                   ('segmentation_files_sha256', 'different pixels')):
                invalid = copy.deepcopy(payload)
                invalid['manifest'][field] = changed
                path.write_text(json.dumps(invalid))
                with self.assertRaisesRegex(ValueError, 'does not match'):
                    read_prompts(argparse.Namespace(out=root), partitions, manifest)
            invalid = copy.deepcopy(payload)
            invalid['box_padding_applied'] = .08
            path.write_text(json.dumps(invalid))
            with self.assertRaisesRegex(ValueError, 'padded boxes'):
                read_prompts(argparse.Namespace(out=root), partitions, manifest)

    def test_padding_is_total_size_growth_and_clips_at_boundary(self):
        box = torch.tensor([[100., 200., 300., 600.], [0., 0., 100., 100.]])
        expected = torch.tensor([[92., 184., 308., 616.], [0., 0., 104., 104.]])
        self.assertTrue(torch.allclose(padded_boxes(box, .08), expected, atol=1e-4))
        self.assertTrue(torch.equal(padded_boxes(box, 0), box))
        for invalid in (torch.tensor([[4., 0., 2., 8.]]), torch.tensor([[-1., 0., 4., 5.]]),
                        torch.tensor([[0., 0., float('nan'), 8.]])):
            with self.assertRaises(ValueError):
                padded_boxes(invalid, .08)

    def test_non_square_image_mask_pair_and_deterministic_augmentation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = np.arange(20*40*3, dtype=np.uint8).reshape(20, 40, 3)
            mask = np.zeros((20, 40), np.uint8)
            mask[2:10, 8:20] = 255
            cv2.imwrite(str(root/'mri.png'), image)
            cv2.imwrite(str(root/'mask.png'), mask)
            record = {'img_path': 'mri.png', 'mask_path': 'mask.png', 'sample_id': 'case', 'sub_class_label': 1}
            sample = HuyMedSAMDataset([record], root)[0]
            self.assertEqual(sample['image'].shape, (3, 1024, 1024))
            self.assertTrue(torch.allclose(sample['box'], torch.tensor([.2, .1, .5, .5])*1024))
            self.assertEqual(int(sample['original_mask'].sum()), 96)
            self.assertEqual(float(sample['image'].min()), 0.)
            self.assertEqual(float(sample['image'].max()), 1.)
            augmented = HuyMedSAMDataset([record], root, train=True)
            augmented.epoch = 7
            a, b = augmented[0], augmented[0]
            self.assertTrue(torch.equal(a['image'], b['image']))
            self.assertTrue(torch.equal(a['mask'], b['mask']))
            self.assertEqual(int(a['original_mask'].sum()), 96)

    def test_padding_selection_uses_only_paired_automatic_validation(self):
        rows = [{'variant': 'lora', 'split': 'val', 'prompt': 'auto', 'padding': p,
                 'sample_id': str(i), 'dice': d} for p, d in ((0., .7), (.08, .8)) for i in range(2)]
        # Test/oracle values would favor the opposite decision, but must have no influence.
        rows += [{'variant': 'lora', 'split': 'test', 'prompt': 'auto', 'padding': 0., 'sample_id': 'z', 'dice': 1.},
                 {'variant': 'lora', 'split': 'val', 'prompt': 'oracle_gt', 'padding': 0., 'sample_id': 'z', 'dice': 1.}]
        self.assertEqual(select_padding(rows)['selected_padding'], .08)
        for row in rows:
            row['dice'] = .8
        self.assertEqual(select_padding(rows)['selected_padding'], 0.)
        rows[0]['sample_id'] = 'different'
        with self.assertRaises(ValueError):
            select_padding(rows)

    def test_official_probability_resize_order(self):
        low = torch.tensor([[[[-9., 1.], [2., 4.]]]])
        expected = torch.nn.functional.interpolate(low.sigmoid(), size=(3, 5), mode='bilinear', align_corners=False)[0, 0] > .5
        self.assertTrue(np.array_equal(mask_from_logits(low, (3, 5)), expected.numpy()))


class TestTinySAMTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls._prev_threads)

    def test_checkpointing_preserves_forward_gradients_and_frozen_weights(self):
        torch.manual_seed(8)
        plain = tiny_sam()
        checked = enable_gradient_checkpointing(copy.deepcopy(plain))
        plain.train(); checked.train()
        self.assertFalse(checked.sam.image_encoder.training)
        batch = tiny_batches()[0]
        frozen = {n: p.clone() for n, p in checked.named_parameters() if not p.requires_grad}
        a = plain(batch['image'], batch['box'])
        b = checked(batch['image'], batch['box'])
        self.assertTrue(torch.allclose(a, b, atol=1e-6))
        a.square().mean().backward(); b.square().mean().backward()
        for (name, pa), (_, pb) in zip(plain.named_parameters(), checked.named_parameters()):
            if pa.requires_grad:
                # SAM's quality-prediction head has no mask-loss objective.
                if pa.grad is None:
                    self.assertIsNone(pb.grad, name)
                else:
                    self.assertIsNotNone(pb.grad, name)
                    self.assertTrue(torch.allclose(pa.grad, pb.grad, atol=1e-6), name)
            else:
                self.assertIsNone(pb.grad, name)
        optimizer = torch.optim.AdamW(checked.param_groups())
        optimizer.step()
        self.assertTrue(any(float(p.grad.abs().sum()) > 0 for n,p in checked.named_parameters() if 'lora_B' in n))
        for name, before in frozen.items():
            self.assertTrue(torch.equal(dict(checked.named_parameters())[name], before), name)

    def test_batched_decoder_matches_separate_images(self):
        torch.manual_seed(4)
        model = tiny_sam().eval()
        batch = tiny_batches()
        with torch.no_grad():
            embeds = model.sam.image_encoder(torch.cat([b['image'] for b in batch]))
            boxes = torch.cat([b['box'] for b in batch])
            together = decode_embeddings(model, embeds, boxes)
            separate = torch.cat([decode_embeddings(model, embeds[i:i+1], boxes[i:i+1]) for i in range(3)])
        self.assertTrue(torch.allclose(together, separate, atol=1e-6))

    def test_interrupted_training_resume_matches_uninterrupted(self):
        import engine.train_medsam_lora_huy as engine
        torch.manual_seed(5)
        base = tiny_sam()
        batches = tiny_batches()
        prompts = {str(i): {'box_1024': [10., 8., 24., 22.], 'detected': True} for i in range(3)}
        partitions = {'train': [1,2,3], 'val': [4,5,6], 'test': [7,8,9]}
        identity = {'protocol': 'tiny offline resume integration test'}
        with tempfile.TemporaryDirectory() as folder:
            full, resumed = Path(folder)/'full', Path(folder)/'resumed'
            full.mkdir(); resumed.mkdir()
            with patch.object(engine, 'load_model', side_effect=lambda args: enable_gradient_checkpointing(copy.deepcopy(base))), \
                 patch.object(engine, 'data_loader', side_effect=lambda *a, **k: batches):
                train(arguments(full), partitions, prompts, identity)
                original = engine.train_epoch
                def interrupt(*a, **k):
                    if a[6] == 2:
                        raise KeyboardInterrupt('simulated disconnect at epoch boundary')
                    return original(*a, **k)
                with patch.object(engine, 'train_epoch', side_effect=interrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        train(arguments(resumed), partitions, prompts, identity)
                first = load_run_checkpoint(resumed/'loss_latest.pth', identity)
                self.assertEqual(first['epoch'], 1)
                train(arguments(resumed), partitions, prompts, identity)
                engine.evaluate(arguments(resumed), partitions, prompts, identity)
            a = load_run_checkpoint(full/'loss_latest.pth', identity)
            b = load_run_checkpoint(resumed/'loss_latest.pth', identity)
            for key in a['model_state']:
                self.assertTrue(torch.equal(a['model_state'][key], b['model_state'][key]), key)
            for row_a, row_b in zip(a['history'], b['history']):
                for key in ('train_loss', 'val_loss', 'lr_lora', 'bad_epochs'):
                    self.assertEqual(row_a[key], row_b[key])
            self.assertEqual(a['scheduler'], b['scheduler'])
            self.assertEqual(a['scaler'], b['scaler'])
            with self.assertRaises(ValueError):
                load_run_checkpoint(resumed/'loss_latest.pth', {'protocol': 'changed'})
            self.assertEqual(best_payload(b)['epoch'], b['best_epoch'])
            evaluated = json.loads((resumed/'evaluation_summary.json').read_text())
            self.assertEqual(len(evaluated['groups']), 16)
            self.assertTrue(all(g['overall']['n'] == 3 for g in evaluated['groups']))
            self.assertTrue((resumed/'learning_and_padding.png').is_file())

    def test_evaluation_includes_detector_misses_and_undefined_hd95(self):
        import engine.train_medsam_lora_huy as engine
        model = tiny_sam().eval()
        prompts = {str(i): {'box_1024': [10., 8., 24., 22.], 'detected': False} for i in range(3)}
        with tempfile.TemporaryDirectory() as folder, patch.object(engine, 'data_loader', return_value=tiny_batches()):
            rows = evaluate_rows(model, [1,2,3], prompts, arguments(folder), 'lora', 'test')
        automatic = [r for r in rows if r['prompt'] == 'auto']
        self.assertEqual(len(automatic), 6)
        self.assertTrue(all(r['dice'] == 0 and r['pred_empty'] for r in automatic))
        summary = summarize(automatic)
        self.assertIsNone(summary['hd95_pixels']['mean'])
        self.assertEqual(summary['hd95_pixels']['n_defined'], 0)

    def test_sync_copies_complete_checkpoints_to_designated_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root/'run'; out.mkdir()
            (out/'loss_latest.pth').write_bytes(b'complete')
            (out/'loss_latest.pth.tmp').write_bytes(b'incomplete')
            args = arguments(out); args.sync_dir = root/'drive'
            sync_outputs(args)
            self.assertEqual((args.sync_dir/'loss_latest.pth').read_bytes(), b'complete')
            self.assertFalse((args.sync_dir/'loss_latest.pth.tmp').exists())


if __name__ == '__main__':
    unittest.main()
