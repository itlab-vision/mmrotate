_base_ = ['./cfa_r152_fpn_40e_dota_ms_oc.py']

data_root = 'data/split_ms-cfa_dota_1_0/'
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
