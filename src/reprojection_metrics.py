"""Full-image reprojection scores and historical masked SSIM diagnostics."""
import cv2
import numpy as np


def masked_ssim(reference,prediction,mask):
    mask=cv2.erode(np.asarray(mask,dtype=np.uint8),np.ones((11,11),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
    count=int(mask.sum())
    if count<=100:return None,count
    a=np.asarray(reference,dtype=np.float64)/255.;b=np.asarray(prediction,dtype=np.float64)/255.
    blur=lambda image:cv2.GaussianBlur(image,(11,11),1.5)
    ma,mb=blur(a),blur(b);va,vb=blur(a*a)-ma*ma,blur(b*b)-mb*mb;cov=blur(a*b)-ma*mb
    value=(((2*ma*mb+.01**2)*(2*cov+.03**2))/((ma*ma+mb*mb+.01**2)*(va+vb+.03**2))).mean(2)
    return float(value[mask].mean()),count


FULL_IMAGE_PROTOCOL=dict(scope='All native image pixels including uncovered black pixels',
    color='Mean over RGB channels;BGR ordering gives identical scores',
    psnr='MSE on[0,1],floor1e-10;mean of per-view dB across heldout cameras',
    ssim='11x11Gaussian,sigma1.5,K1=.01,K2=.03,population covariance,REFLECT_101 padding;all pixel centers,no mask/erosion')


def full_image_scores(reference,prediction):
    """Full-image PSNR/SSIM on uint8 images;holes are ordinary black pixels."""
    a=np.asarray(reference);b=np.asarray(prediction)
    if a.shape!=b.shape or a.ndim!=3 or a.shape[2]!=3 or a.dtype!=np.uint8 or b.dtype!=np.uint8:
        raise ValueError('Expected same-shape HxWx3 uint8 images')
    a=a.astype(np.float64)/255.;b=b.astype(np.float64)/255.
    mse=float(np.square(a-b).mean())
    psnr=float(-10*np.log10(max(mse,1e-10)))
    blur=lambda image:cv2.GaussianBlur(image,(11,11),1.5,borderType=cv2.BORDER_REFLECT_101)
    ma,mb=blur(a),blur(b);va,vb=blur(a*a)-ma*ma,blur(b*b)-mb*mb;cov=blur(a*b)-ma*mb
    value=((2*ma*mb+.01**2)*(2*cov+.03**2))/((ma*ma+mb*mb+.01**2)*(va+vb+.03**2))
    return psnr,float(value.mean())


def full_reprojection_row(frame,truth,names,views,masks):
    common=np.logical_and.reduce(masks)
    row=dict(frame=int(frame),common_pixels=int(common.sum()),common_coverage=float(common.mean()))
    for name,image,mask in zip(names,views,masks):
        p,s=full_image_scores(truth,image)
        row.update({f'{name}_coverage':float(mask.mean()),f'{name}_psnr_full_db':p,f'{name}_ssim_full':s})
    return row


MASKED_IMAGE_PROTOCOL=dict(scope='Common valid mask:intersection of all projected supports after identical fill',
    psnr='RGB MSE over the same common pixels for every arm;minimum101valid pixels',
    ssim='11x11Gaussian,sigma1.5;RGB mean over windows whose121pixels are all common-valid;mask eroded5pixels',
    aggregation='Mean per-view scores;report valid view counts and coverage separately')


def masked_reprojection_row(frame,truth,names,views,masks):
    from src.colored_cloud import masked_psnr
    common=np.logical_and.reduce(masks);n=int(common.sum())
    row=dict(frame=int(frame),common_pixels=n,common_coverage=float(common.mean()))
    for name,image,mask in zip(names,views,masks):
        own=int(mask.sum());ssim,count=masked_ssim(truth,image,common)
        row.update({f'{name}_coverage':float(mask.mean()),
            f'{name}_psnr_common_db':float(masked_psnr(truth,image,common,n)) if n>100 else None,
            f'{name}_psnr_own_db':float(masked_psnr(truth,image,mask,own)) if own>100 else None,
            f'{name}_ssim_common':ssim})
        row['ssim_common_pixels']=count
    return row
