using UnityEngine;
using System.Linq;
using NUnit.Framework;
using System.Collections.Generic;


#if UNITY_EDITOR

using UnityEditor;

[CustomEditor(typeof(CopyHandsPose))]
public class CopyHandsPosenEditor : Editor
{
    public override void OnInspectorGUI()
    {
        serializedObject.Update();


        base.OnInspectorGUI();


        GUILayout.Label("To put the targeted hands in the same pose than the origin hands:", EditorStyles.boldLabel);
        CopyHandsPose t = target as CopyHandsPose;


        if (GUILayout.Button("Align Hand pose"))
        {

            t.AlignHands();
            EditorUtility.SetDirty(t);

        }



    }

}









#endif



public class CopyHandsPose : MonoBehaviour
{
    public Transform[] originHands;
    public Transform[] targetHands;

    public bool mimicContinuously = false;



    List<Transform> originFingers = new List<Transform>();

    List<Transform> destinationFingers = new List<Transform>();


    void Start()
    {

        int i = 0;
        foreach (Transform targetedH in targetHands)
        {

            Transform[] targetFingers = targetedH.GetComponentsInChildren<Transform>();
            
            Transform[] originFs = originHands[i].GetComponentsInChildren<Transform>();

            //originFingers.AddRange(originFs);
            destinationFingers.AddRange(targetFingers);
            
           // foreach(Transform t in targetHands)
           //     destinationFingers.Remove(t);


            //destinationFingers.Remove(0)
            foreach (Transform t in targetFingers)
            {
                Transform o = originFs.FirstOrDefault(x => x.name.Contains(t.name));
                if (o != null)
                    originFingers.Add(o);


            }

            i++;

        }

       
        Debug.Log("I have " + destinationFingers.Count +" fingers ready to be aligned to " + originFingers.Count);

        AlignHands();
    }



    public void AlignHands()
    {
        /*
        int i = 0;
        foreach (Transform targetedH in targetHands)
        {
    
            Transform[] targetFingers = targetedH.GetComponentsInChildren<Transform>();
            Transform[] originFingers = originHands[i].GetComponentsInChildren<Transform>();


            foreach (Transform t in targetFingers)
            {
                Transform o = originFingers.FirstOrDefault(x => x.name.Equals(t.name));
                if(o != null) 
                    t.localRotation = o.localRotation;  

            }

            i++;
        
        }
        */

        int i = 0;


      
      
        foreach (Transform dF in destinationFingers)
        {
            //dF.localRotation = originFingers[i].localRotation;
            dF.rotation = originFingers[i].rotation;
            //Debug.Log("origin finger " + originFingers[i].name + "has rotation " + originFingers[i].localRotation);
            //Debug.Log("destination finger " + dF.name + "has rotation " + dF.localRotation);
            i++;

        }



    }


    
    private void LateUpdate()
    {
        if (mimicContinuously)
            AlignHands();
    }

    /*
    private void OnAnimatorIK(int layerIndex)
    {
        if (mimicContinuously)
            AlignHands();
    }
    */

}
