
# python imports
import os
import copy
import numpy as np
import tensorflow as tf
from keras import models
import keras.layers as KL

# third-party imports
from ext.lab2im import layers as layers
from ext.lab2im import utils, edit_volumes
from ext.neuron import models as nrn_models
from ext.lab2im import edit_tensors as l2i_et


def sample_segmentation_pairs(image_dir,
                              labels_dir,
                              results_dir,
                              n_examples,
                              path_model,
                              segmentation_labels,
                              n_neutral_labels=None,
                              batchsize=1,
                              flipping=True,
                              scaling_bounds=.15,
                              rotation_bounds=15,
                              shearing_bounds=.012,
                              translation_bounds=False,
                              nonlin_std=3.,
                              nonlin_scale=.04,
                              min_res=1.,
                              max_res_iso=4.,
                              max_res_aniso=8.,
                              noise_std_lr=3.,
                              blur_range=1.03,
                              bias_field_std=.5,
                              bias_scale=.025,
                              noise_std=10,
                              gamma_std=.5):

""

    # prepare data files
    path_images = utils.list_images_in_folder(image_dir)
    path_labels = utils.list_images_in_folder(labels_dir)
    assert len(path_images) == len(path_labels), "There should be as many images as label maps."

    # prepare results subfolders
    gt_result_dir = os.path.join(results_dir, 'labels_gt')
    pred_result_dir = os.path.join(results_dir, 'labels_seg')
    utils.mkdir(gt_result_dir)
    utils.mkdir(pred_result_dir)

    # get label lists
    segmentation_labels, _ = utils.get_list_labels(label_list=segmentation_labels, labels_dir=labels_dir)
    n_labels = np.size(np.unique(segmentation_labels))

    # create augmentation model
    im_shape, _, n_dims, n_channels, _, atlas_res = utils.get_volume_info(path_images[0], aff_ref=np.eye(4))
    augmentation_model = build_augmentation_model(im_shape,
                                                  n_channels,
                                                  segmentation_labels,
                                                  n_neutral_labels,
                                                  n_dims,
                                                  atlas_res,
                                                  flipping=flipping,
                                                  aff=np.eye(4),
                                                  scaling_bounds=scaling_bounds,
                                                  rotation_bounds=rotation_bounds,
                                                  shearing_bounds=shearing_bounds,
                                                  translation_bounds=translation_bounds,
                                                  nonlin_std=nonlin_std,
                                                  nonlin_shape_factor=nonlin_scale,
                                                  min_res=min_res,
                                                  max_res_iso=max_res_iso,
                                                  max_res_aniso=max_res_aniso,
                                                  noise_std_lr=noise_std_lr,
                                                  blur_range=blur_range,
                                                  bias_field_std=bias_field_std,
                                                  bias_shape_factor=bias_scale,
                                                  noise_std=noise_std,
                                                  gamma_std=gamma_std)
    unet_input_shape = augmentation_model.output[0].get_shape().as_list()[1:]

    # prepare the segmentation model
    unet_model = nrn_models.unet(nb_features=24,
                                 input_shape=unet_input_shape,
                                 nb_levels=5,
                                 conv_size=3,
                                 nb_labels=n_labels,
                                 feat_mult=2,
                                 nb_conv_per_level=2,
                                 batch_norm=-1,
                                 activation='elu',
                                 input_model=augmentation_model)

    # get generative model
    train_example_gen = build_model_inputs(path_images, path_labels, batchsize)
    segmentation_labels = np.unique(segmentation_labels)

    # redefine model to output deformed image, deformed GT labels, and predicted labels
    list_output_tensors = [unet_model.get_layer('labels_out').output, unet_model.output]
    generation_model = models.Model(inputs=unet_model.inputs, outputs=list_output_tensors)
    generation_model.load_weights(path_model, by_name=True)

    # generate !
    n = len(str(n_examples))
    i = 1
    while i <= n_examples:

        # predict new segmentation
        outputs = generation_model.predict(next(train_example_gen))

        # save results
        for (output, name, res_dir) in zip(outputs,
                                           ['labels_gt', 'labels_pred_argmax_convert'],
                                           [gt_result_dir, pred_result_dir]):
            for b in range(batchsize):
                tmp_name = copy.deepcopy(name)
                tmp_output = np.squeeze(output[b, ...])
                if '_argmax' in tmp_name:
                    tmp_output = tmp_output.argmax(-1)
                    tmp_name = tmp_name.replace('_argmax', '')
                if '_convert' in tmp_name:
                    tmp_output = segmentation_labels[tmp_output]
                    tmp_name = tmp_name.replace('_convert', '')
                path = os.path.join(res_dir, tmp_name + '_%.{}d'.format(n) % i + '.nii.gz')
                if batchsize > 1:
                    path = path.replace('.nii.gz', '_%s.nii.gz' % (b + 1))
                utils.save_volume(tmp_output, np.eye(4), None, path)

        i += 1


def build_augmentation_model(im_shape,
                             n_channels,
                             segmentation_labels,
                             n_neutral_labels,
                             n_dims,
                             atlas_res,
                             flipping=True,
                             aff=None,
                             scaling_bounds=0.15,
                             rotation_bounds=15,
                             shearing_bounds=0.012,
                             translation_bounds=False,
                             nonlin_std=3.,
                             nonlin_shape_factor=.0625,
                             min_res=1.,
                             max_res_iso=4.,
                             max_res_aniso=8.,
                             noise_std_lr=3.,
                             blur_range=1.03,
                             bias_field_std=.5,
                             bias_shape_factor=.025,
                             noise_std=10,
                             gamma_std=.5):

    # define model inputs
    image_input = KL.Input(shape=im_shape+[n_channels], name='image_input')
    labels_input = KL.Input(shape=im_shape + [1], name='labels_input', dtype='int32')

    # deform labels
    labels, image = layers.RandomSpatialDeformation(scaling_bounds=scaling_bounds,
                                                    rotation_bounds=rotation_bounds,
                                                    shearing_bounds=shearing_bounds,
                                                    translation_bounds=translation_bounds,
                                                    nonlin_std=nonlin_std,
                                                    nonlin_scale=nonlin_shape_factor,
                                                    inter_method=['nearest', 'linear'])([labels_input, image_input])

    # flipping
    if flipping:
        assert aff is not None, 'aff should not be None if flipping is True'
        labels, image = layers.RandomFlip(edit_volumes.get_ras_axes(aff, n_dims)[0], [True, False],
                                          segmentation_labels, n_neutral_labels)([labels, image])

    # apply bias field
    if bias_field_std > 0:
        image = layers.BiasFieldCorruption(bias_field_std, bias_shape_factor, False)(image)

    # intensity augmentation
    image = layers.IntensityAugmentation(noise_std, gamma_std=gamma_std, contrast_inversion=True)(image)

    # loop over channels
    channels = list()
    split = KL.Lambda(lambda x: tf.split(x, [1] * n_channels, axis=-1))(image) if (n_channels > 1) else [image]
    for i, channel in enumerate(split):

        # reformat resolution range parameters
        min_res = np.array(utils.reformat_to_list(min_res, length=n_dims, dtype='float'))
        max_res_iso = np.array(utils.reformat_to_list(max_res_iso, length=n_dims, dtype='float'))
        max_res_aniso = np.array(utils.reformat_to_list(max_res_aniso, length=n_dims, dtype='float'))
        max_res = np.maximum(max_res_iso, max_res_aniso)

        # sample resolution and thickness (blurring res)
        resolution, blur_res = layers.SampleResolution(min_res, max_res_iso, max_res_aniso)(channel)
        sigma = l2i_et.blurring_sigma_for_downsampling(atlas_res, resolution, thickness=blur_res)

        # blur and downsample/resample
        channel = layers.DynamicGaussianBlur(0.75 * max_res / np.array(atlas_res), blur_range)([channel, sigma])
        channel = layers.MimicAcquisition(atlas_res, min_res, im_shape, False, noise_std_lr)([channel, resolution])
        channels.append(channel)

    # concatenate all channels back
    image = KL.Lambda(lambda x: tf.concat(x, -1))(channels) if len(channels) > 1 else channels[0]

    # build model (dummy layer enables to keep the labels when plugging this model to other models)
    labels = KL.Lambda(lambda x: tf.cast(x, dtype='int32'), name='labels_out')(labels)
    image = KL.Lambda(lambda x: x[0], name='image_out')([image, labels])
    brain_model = models.Model(inputs=[image_input, labels_input], outputs=[image, labels])

    return brain_model


def build_model_inputs(path_images, path_label_maps, batchsize=1):

    # get label info
    _, _, n_dims, n_channels, _, _ = utils.get_volume_info(path_images[0])

    # Generate!
    while True:

        # randomly pick as many images as batchsize
        indices = np.random.randint(len(path_label_maps), size=batchsize)

        # initialise input lists
        list_images = list()
        list_label_maps = list()

        for idx in indices:

            # add image
            image = utils.load_volume(path_images[idx], aff_ref=np.eye(4))
            if n_channels > 1:
                list_images.append(utils.add_axis(image, axis=0))
            else:
                list_images.append(utils.add_axis(image, axis=[0, -1]))

            # add labels
            labels = utils.load_volume(path_label_maps[idx], dtype='int', aff_ref=np.eye(4))
            list_label_maps.append(utils.add_axis(labels, axis=[0, -1]))

        # build list of inputs of augmentation model
        list_inputs = [list_images, list_label_maps]
        if batchsize > 1:  # concatenate individual input types if batchsize > 1
            list_inputs = [np.concatenate(item, 0) for item in list_inputs]
        else:
            list_inputs = [item[0] for item in list_inputs]

        yield list_inputs
