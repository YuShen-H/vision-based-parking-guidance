/* Keep the recorded interface locked until the last operation has finished. */
function webCamera(seconds) {
  const ease=(a,b)=>{const u=Math.max(0,Math.min(1,(seconds-a)/(b-a)));return u*u*(3-2*u);};
  const pull=ease(42,42.6),drift=ease(42.6,45);
  const w=1740-862*pull-55*drift,h=w*1528/2880;
  const cx=960+370*pull+22*drift,cy=580-25*pull-10*drift;
  return {x:cx-w/2,y:cy-h/2,w,h,z:1,left:0,top:0};
}
if(typeof module!=='undefined' && module.exports)module.exports=webCamera;
