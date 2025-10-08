


# python imports
import os
import numpy as np
import tensorflow as tf
from keras import models
from keras import layers as KL

# project imports
from SynthSeg import metrics_model as metrics
from SynthSeg.training import train_model
from SynthSeg.labels_to_image_model import get_shapes
from SynthSeg.training_supervised import build_model_inputs

# third-party imports
from ext.lab2im import utils, layers
from ext.neuron import models as nrn_models


def training(list_paths_input_labels,
             list_paths_target_labels,
             model_dir,
             input_segmentation_labels,
             target_segmentation_labels=None,
             subjects_prob=None,
             batchsize=1,
             output_shape=None,
             scaling_bounds=.2,
             rotation_bounds=15,
             shearing_bounds=.012,
             nonlin_std=3.,
             nonlin_scale=.04,
             prob_erosion_dilation=0.3,
             min_erosion_dilation=4,
             max_erosion_dilation=5,
             n_levels=5,
             nb_conv_per_level=2,
             conv_size=5,
             unet_feat_count=16,
             feat_multiplier=2,
             activation='elu',
             skip_n_concatenations=2,
             lr=1e-4,
             wl2_epochs=1,
             dice_epochs=50,
             steps_per_epoch=10000,
             checkpoint=None):
    
    # check epochs
    assert (wl2_epochs > 0) | (dice_epochs > 0), \
        'either wl2_epochs or dice_epochs must be positive, had {0} and {1}'.format(wl2_epochs, dice_epochs)

    # prepare data files
    input_label_list, _ = utils.get_list_labels(label_list=input_segmentation_labels)
    if target_segmentation_labels is None:
        target_label_list = input_label_list
    else:
        target_label_list, _ = utils.get_list_labels(label_list=target_segmentation_labels)
    n_labels = np.size(target_label_list)

    # create augmentation model
    labels_shape, _, _, _, _, _ = utils.get_volume_info(list_paths_input_labels[0], aff_ref=np.eye(4))
    augmentation_model = build_augmentation_model(labels_shape,
                                                  input_label_list,
                                                  crop_shape=output_shape,
                                                  output_div_by_n=2 ** n_levels,
                                                  scaling_bounds=scaling_bounds,
                                                  rotation_bounds=rotation_bounds,
                                                  shearing_bounds=shearing_bounds,
                                                  nonlin_std=nonlin_std,
                                                  nonlin_scale=nonlin_scale,
                                                  prob_erosion_dilation=prob_erosion_dilation,
                                                  min_erosion_dilation=min_erosion_dilation,
                                                  max_erosion_dilation=max_erosion_dilation)
    unet_input_shape = augmentation_model.output[0].get_shape().as_list()[1:]

    # prepare the segmentation model
    l2l_model = nrn_models.unet(input_model=augmentation_model,
                                input_shape=unet_input_shape,
                                nb_labels=n_labels,
                                nb_levels=n_levels,
                                nb_conv_per_level=nb_conv_per_level,
                                conv_size=conv_size,
                                nb_features=unet_feat_count,
                                feat_mult=feat_multiplier,
                                activation=activation,
                                batch_norm=-1,
                                skip_n_concatenations=skip_n_concatenations,
                                name='l2l')

    # input generator
    model_inputs = build_model_inputs(path_inputs=list_paths_input_labels,
                                      path_outputs=list_paths_target_labels,
                                      batchsize=batchsize,
                                      subjects_prob=subjects_prob,
                                      dtype_input='int32')
    input_generator = utils.build_training_generator(model_inputs, batchsize)

    # pre-training with weighted L2, input is fit to the softmax rather than the probabilities
    if wl2_epochs > 0:
        wl2_model = models.Model(l2l_model.inputs, [l2l_model.get_layer('l2l_likelihood').output])
        wl2_model = metrics.metrics_model(wl2_model, target_label_list, 'wl2')
        train_model(wl2_model, input_generator, lr, wl2_epochs, steps_per_epoch, model_dir, 'wl2', checkpoint)
        checkpoint = os.path.join(model_dir, 'wl2_%03d.h5' % wl2_epochs)

    # fine-tuning with dice metric
    dice_model = metrics.metrics_model(l2l_model, target_label_list, 'dice')
    train_model(dice_model, input_generator, lr, dice_epochs, steps_per_epoch, model_dir, 'dice', checkpoint)


def build_augmentation_model(labels_shape,
                             segmentation_labels,
                             crop_shape=None,
                             output_div_by_n=None,
                             scaling_bounds=0.15,
                             rotation_bounds=15,
                             shearing_bounds=0.012,
                             translation_bounds=False,
                             nonlin_std=3.,
                             nonlin_scale=.0625,
                             prob_erosion_dilation=0.3,
                             min_erosion_dilation=4,
                             max_erosion_dilation=7):

    # reformat resolutions and get shapes
    labels_shape = utils.reformat_to_list(labels_shape)
    n_dims, _ = utils.get_dims(labels_shape)
    n_labels = len(segmentation_labels)

    # get shapes
    crop_shape, _ = get_shapes(labels_shape, crop_shape, np.array([1]*n_dims), np.array([1]*n_dims), output_div_by_n)

    # define model inputs
    net_input = KL.Input(shape=labels_shape + [1], name='l2l_noisy_labels_input', dtype='int32')
    target_input = KL.Input(shape=labels_shape + [1], name='l2l_target_input', dtype='int32')

    # deform labels
    noisy_labels, target = layers.RandomSpatialDeformation(scaling_bounds=scaling_bounds,
                                                           rotation_bounds=rotation_bounds,
                                                           shearing_bounds=shearing_bounds,
                                                           translation_bounds=translation_bounds,
                                                           nonlin_std=nonlin_std,
                                                           nonlin_scale=nonlin_scale,
                                                           inter_method='nearest')([net_input, target_input])

    # cropping
    if crop_shape != labels_shape:
        noisy_labels, target = layers.RandomCrop(crop_shape)([noisy_labels, target])

    # random erosion
    if prob_erosion_dilation > 0:
        noisy_labels = layers.RandomDilationErosion(min_erosion_dilation,
                                                    max_erosion_dilation,
                                                    prob=prob_erosion_dilation)(noisy_labels)

    # convert input labels (i.e. noisy_labels) to [0, ... N-1] and make them one-hot
    noisy_labels = layers.ConvertLabels(np.unique(segmentation_labels))(noisy_labels)
    target = KL.Lambda(lambda x: tf.cast(x[..., 0], 'int32'), name='labels_out')(target)
    noisy_labels = KL.Lambda(lambda x: tf.one_hot(x[0][..., 0], depth=n_labels),
                             name='noisy_labels_out')([noisy_labels, target])

    # build model and return
    brain_model = models.Model(inputs=[net_input, target_input], outputs=[noisy_labels, target])
    return brain_model
