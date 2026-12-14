_base_ = ['./strip_rcnn_s_fpn_1x_dota_ms_rr_le90_faahead.py']

data_root = 'data/split_ms_dota_1_0/'
data = dict(
    train=dict(
        ann_file=data_root + 'train/annfiles/',
        img_prefix=data_root + 'train/images/'),
    val=dict(
        ann_file=data_root + 'train/annfiles/',
        img_prefix=data_root + 'train/images/'),
    test=dict(
        ann_file=data_root + 'val/annfiles/',
        img_prefix=data_root + 'val/images/'))
